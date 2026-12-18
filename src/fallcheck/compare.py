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
