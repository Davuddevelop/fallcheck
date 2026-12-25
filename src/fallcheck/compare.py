# Compares two policies on the SAME conditions (two runs.jsonl files made with the same sampling seed and box).
from __future__ import annotations

import os

from .runner import read_runs
from .stats import paired_difference, wilson_interval


def compare(path_a: str, path_b: str) -> dict:
    meta_a, runs_a = read_runs(path_a)
    meta_b, runs_b = read_runs(path_b)
    if len(runs_a) != len(runs_b):
        raise ValueError(f"A has {len(runs_a)} runs but B has {len(runs_b)}. Run both with the same --runs.")
    runs_a, runs_b = sorted(runs_a, key=lambda r: r["run"]), sorted(runs_b, key=lambda r: r["run"])
    if any(a["conditions"] != b["conditions"] for a, b in zip(runs_a, runs_b)):
        raise ValueError("The two files were not run on identical conditions, so they cannot be paired. "
                         "Use the same --seed-sampling, --runs and test box (obs.yaml) for both.")
    cfg_a, cfg_b = meta_a.get("config", {}), meta_b.get("config", {})
    # What counts as a fall, how long a run is and how it is disturbed must match, or the two counts mean different things.
    # The observation and action layouts may differ: that is how two policies differ.
    differ = [k for k in ("fall", "episode", "push", "noise") if cfg_a.get(k) != cfg_b.get(k)]
    if differ:
        told = "; ".join(f"{k}: {cfg_a.get(k)} against {cfg_b.get(k)}" for k in differ)
        raise ValueError(f"The two files were run with different {', '.join(differ)} settings, so their falls cannot be compared "
                         f"({told}). Use the same settings in both obs.yaml files and run again.")
    commands = [next((t.get("value") for t in c.get("observation", []) if t.get("term") == "command"), None) for c in (cfg_a, cfg_b)]
    if None not in commands and commands[0] != commands[1]:
        raise ValueError(f"The two files were run with different commands ({commands[0]} against {commands[1]}), which is a different "
                         "task. Use the same command in both obs.yaml files and run again.")
    warnings = []
    if cfg_a.get("robot") != cfg_b.get("robot"):
        warnings.append(f"the robot settings differ ({cfg_a.get('robot')} against {cfg_b.get('robot')}).")
    for key, what in (("model_hash", "the robot model file is not the same in both runs, so the difference includes what changed in it"),
                      ("mujoco", "the two runs used different MuJoCo versions")):
        if meta_a.get(key) != meta_b.get(key):
            warnings.append(f"{what} ({meta_a.get(key)} against {meta_b.get(key)}).")
    inc_a, inc_b = meta_a.get("model_includes_hash"), meta_b.get("model_includes_hash")
    if inc_a and inc_b and inc_a != inc_b:                    # older records do not have it: then nothing can be said
        warnings.append("a file the robot model includes is not the same in both runs, so the difference includes what changed "
                        f"in it ({inc_a} against {inc_b}).")
    if cfg_a.get("control") != cfg_b.get("control"):          # a policy may really run at another rate: say it, loudly
        warnings.append(f"the control settings differ ({cfg_a.get('control')} against {cfg_b.get('control')}). Unless each policy "
                        "was trained at its own rate, this comparison is not fair.")
    if cfg_a.get("delay") != cfg_b.get("delay"):
        warnings.append(f"the delay settings differ ({cfg_a.get('delay') or 'none'} against {cfg_b.get('delay') or 'none'}). "
                        "The difference in falls includes what the delay does.")
    fa, fb = [r["fell"] for r in runs_a], [r["fell"] for r in runs_b]
    n = len(fa)
    both = sum(a and b for a, b in zip(fa, fb))
    only_a = sum(a and not b for a, b in zip(fa, fb))
    only_b = sum(b and not a for a, b in zip(fa, fb))
    diff, lo, hi = paired_difference(fa, fb)
    for tag, rows in (("A", runs_a), ("B", runs_b)):
        blown = sum(bool(r.get("blew_up")) for r in rows)
        if blown:
            warnings.append(f"{blown} of {tag}'s runs blew up the simulator (NaN or huge values). They are counted as falls; "
                            "check the model and the physics step before trusting the difference.")
    return {"n": n, "falls_a": sum(fa), "falls_b": sum(fb), "ci_a": wilson_interval(sum(fa), n),
            "ci_b": wilson_interval(sum(fb), n), "both": both, "only_a": only_a, "only_b": only_b,
            "neither": n - both - only_a - only_b, "diff": diff, "diff_lo": lo, "diff_hi": hi,
            "policy_a": meta_a["policy"], "policy_b": meta_b["policy"],
            "warnings": warnings,
            "sim_seeds_differ": meta_a["base_seeds"] != meta_b["base_seeds"]}


def by_condition(path_a: str, path_b: str, nbins: int = 4) -> list:
    """Paired comparison inside each bin of each condition: where does A beat B, and where is it worse?

    The bins are the same equal slices of the declared box that the report uses. Each bin is a smaller paired
    comparison (same runs for A and B), so it has the same kind of interval, just wider because it has fewer runs.
    """
    meta_a, runs_a = read_runs(path_a)
    _, runs_b = read_runs(path_b)
    compare(path_a, path_b)                                    # raises if the two files cannot be paired
    runs_a, runs_b = sorted(runs_a, key=lambda r: r["run"]), sorted(runs_b, key=lambda r: r["run"])
    out = []
    for name, (lo, hi) in meta_a["config"]["box"].items():
        if hi <= lo:
            continue
        width = (hi - lo) / nbins
        for i in range(nbins):
            idx = [k for k, r in enumerate(runs_a)
                   if min(nbins - 1, max(0, int((r["conditions"][name] - lo) / width))) == i]
            if not idx:
                continue
            fa, fb = [int(runs_a[k]["fell"]) for k in idx], [int(runs_b[k]["fell"]) for k in idx]
            diff, dlo, dhi = paired_difference(fa, fb)
            out.append({"condition": name, "lo": lo + i * width, "hi": lo + (i + 1) * width, "n": len(idx),
                        "falls_a": sum(fa), "falls_b": sum(fb), "diff": diff, "diff_lo": dlo, "diff_hi": dhi,
                        "excludes_zero": dlo > 0 or dhi < 0})
    return out


def format_by_condition(rows: list) -> str:
    flagged = sum(r["excludes_zero"] for r in rows)
    lines = ["", "By condition (4 equal bins across each range; A minus B, paired; * = interval excludes zero)",
             f"{'condition':<20}{'range':<16}{'runs':>5}{'A':>5}{'B':>5}   {'A-B points':<12}95% interval"]
    for r in rows:
        if r["falls_a"] + r["falls_b"] == 0:       # no information: a bootstrap here would show a fake "certain" interval
            lines.append(f"{r['condition']:<20}{r['lo']:>6.2f} to {r['hi']:<6.2f}{r['n']:>5}{0:>5}{0:>5}   no falls in either policy")
            continue
        if r["diff_lo"] == r["diff_hi"] == 0 and r["diff"] == 0:     # no run where only one fell: see above
            lines.append(f"{r['condition']:<20}{r['lo']:>6.2f} to {r['hi']:<6.2f}{r['n']:>5}{r['falls_a']:>5}{r['falls_b']:>5}   "
                         "no run where only one fell")
            continue
        lines.append(f"{r['condition']:<20}{r['lo']:>6.2f} to {r['hi']:<6.2f}{r['n']:>5}{r['falls_a']:>5}{r['falls_b']:>5}   "
                     f"{100 * r['diff']:+6.1f}{'*' if r['excludes_zero'] else ' ':<5} {100 * r['diff_lo']:+.1f} to {100 * r['diff_hi']:+.1f}")
    lines.append(f"{len(rows)} bins were compared, so about {0.05 * len(rows):.1f} would look different by chance alone even if the two "
                 f"policies were identical; {flagged} were flagged. Treat single flagged bins as leads to check, not findings. "
                 "Each bin has few runs, so its interval is wide.")
    return "\n".join(lines)


def _name(policy: str) -> str:
    """Show only the file name of a policy path (full paths can reveal usernames and folder layouts)."""
    return os.path.basename(policy.replace("\\", "/")) if ("/" in policy or "\\" in policy) else policy


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _short(a: str, b: str) -> tuple:
    """File names; with the parent folder when the two names would otherwise read the same."""
    x, y = _name(a), _name(b)
    if x == y and a != b:
        x, y = ("/".join(p.replace("\\", "/").split("/")[-2:]) for p in (a, b))
    return x, y


def no_discordant(n: int) -> str:
    """When no condition separated the two, a bootstrap says "0.0 to 0.0", which claims far too much. Rule of three instead."""
    return (f"In none of the {n} conditions did only one of the two fall, so these runs show no difference. That is not proof that "
            f"they are equal: conditions where only one of them falls could still be up to about {min(100.0, 300 / n):.1f}% of the test "
            "box (rule of three, 95%).")


def format_comparison(c: dict, names: tuple | None = None) -> str:
    n, d = c["n"], c["diff"]
    pa, pb = _short(c["policy_a"], c["policy_b"])
    if names:
        pa, pb = f"{names[0]} ({pa})", f"{names[1]} ({pb})"
    lines = [f"A: {pa}", f"B: {pb}", "",
             f"A fell in {c['falls_a']}/{n} runs = {_pct(c['falls_a'] / n)}  (95% Wilson interval {_pct(c['ci_a'][0])} to {_pct(c['ci_a'][1])})",
             f"B fell in {c['falls_b']}/{n} runs = {_pct(c['falls_b'] / n)}  (95% Wilson interval {_pct(c['ci_b'][0])} to {_pct(c['ci_b'][1])})", "",
             f"On the same {n} conditions:  fell under both: {c['both']}   only A: {c['only_a']}   only B: {c['only_b']}   neither: {c['neither']}", ""]
    if not c["only_a"] + c["only_b"]:
        lines.append("Difference (A minus B): +0.0 percentage points: these runs cannot tell the two policies apart.")
        lines.append(no_discordant(n))
    else:
        lines.append(f"Difference (A minus B): {100 * d:+.1f} percentage points, 95% paired-bootstrap interval "
                     f"{100 * c['diff_lo']:+.1f} to {100 * c['diff_hi']:+.1f}")
        if c["diff_lo"] > 0 or c["diff_hi"] < 0:
            lines.append(f"The interval does not include zero: in this box, {'A' if d > 0 else 'B'} fell more often.")
        else:
            lines.append("The interval includes zero: these runs cannot tell the two policies apart.")
    if c["sim_seeds_differ"]:
        lines.append("Note: the simulator/policy seeds differ between the two files; the conditions are still identical.")
    lines += [f"WARNING: {w}" for w in c.get("warnings", [])]
    lines.append("This compares the policies inside the declared box, in simulation. It says nothing about conditions outside it.")
    return "\n".join(lines)
