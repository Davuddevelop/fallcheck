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
    fa, fb = [r["fell"] for r in runs_a], [r["fell"] for r in runs_b]
    n = len(fa)
    both = sum(a and b for a, b in zip(fa, fb))
    only_a = sum(a and not b for a, b in zip(fa, fb))
    only_b = sum(b and not a for a, b in zip(fa, fb))
    diff, lo, hi = paired_difference(fa, fb)
    return {"n": n, "falls_a": sum(fa), "falls_b": sum(fb), "ci_a": wilson_interval(sum(fa), n),
            "ci_b": wilson_interval(sum(fb), n), "both": both, "only_a": only_a, "only_b": only_b,
            "neither": n - both - only_a - only_b, "diff": diff, "diff_lo": lo, "diff_hi": hi,
            "policy_a": meta_a["policy"], "policy_b": meta_b["policy"],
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


def format_comparison(c: dict) -> str:
    n, d = c["n"], c["diff"]
    lines = [f"A: {_name(c['policy_a'])}", f"B: {_name(c['policy_b'])}", "",
             f"A fell in {c['falls_a']}/{n} runs = {_pct(c['falls_a'] / n)}  (95% Wilson interval {_pct(c['ci_a'][0])} to {_pct(c['ci_a'][1])})",
             f"B fell in {c['falls_b']}/{n} runs = {_pct(c['falls_b'] / n)}  (95% Wilson interval {_pct(c['ci_b'][0])} to {_pct(c['ci_b'][1])})", "",
             f"On the same {n} conditions:  fell under both: {c['both']}   only A: {c['only_a']}   only B: {c['only_b']}   neither: {c['neither']}", "",
             f"Difference (A minus B): {100 * d:+.1f} percentage points, 95% paired-bootstrap interval "
             f"{100 * c['diff_lo']:+.1f} to {100 * c['diff_hi']:+.1f}"]
    if c["diff_lo"] > 0 or c["diff_hi"] < 0:
        lines.append(f"The interval does not include zero: in this box, {'A' if d > 0 else 'B'} fell more often.")
    else:
        lines.append("The interval includes zero: these runs cannot tell the two policies apart.")
    if c["sim_seeds_differ"]:
        lines.append("Note: the simulator/policy seeds differ between the two files; the conditions are still identical.")
    lines.append("This compares the policies inside the declared box, in simulation. It says nothing about conditions outside it.")
    return "\n".join(lines)
