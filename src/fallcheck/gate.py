# The check a team runs on every new version of a policy: is it worse than the last one, on the same conditions?
from __future__ import annotations

import math
import os
import subprocess
import tempfile

from .compare import by_condition, compare, no_discordant
from .policy import external_files, is_code, policy_hash
from .report import LABELS
from .runner import check

ALPHA = 0.05      # how often two equally good policies may look different by luck: 1 in 20, so "worse" at most 1 in 40
MAX_BLOWN = 0.02  # a version with more than this share of runs blown up was not tested: the gate says "error", not "passed"


def sign_test(only_new: int, only_old: int) -> float:
    """Exact two-sided sign test. Only the conditions where one policy fell and the other stayed up can tell them
    apart; if the policies were equally good, each of those would be a coin toss. Returns how often fair tosses
    come out at least this lopsided. Exact, because a bootstrap calls four such conditions out of four a finding."""
    n, k = only_new + only_old, max(only_new, only_old)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def decide(c: dict) -> str:
    """'worse', 'better' or 'no difference found', from compare(new, old)."""
    if sign_test(c["only_a"], c["only_b"]) >= ALPHA:
        return "no difference found"
    return "worse" if c["only_a"] > c["only_b"] else "better"


# ---------- finding the last version ----------
def _git(*args, stdin: bytes | None = None) -> bytes:
    try:
        r = subprocess.run(["git", *args], input=stdin, capture_output=True)
    except FileNotFoundError as e:
        raise ValueError("--baseline-ref needs git, which was not found.") from e
    if r.returncode:
        raise ValueError(f"git {args[0]} failed: {r.stderr.decode(errors='replace').strip()[:300]}")
    return r.stdout


def _is_lfs_pointer(data: bytes) -> bool:
    return data.startswith(b"version https://git-lfs")


def _show(commit: str, rel: str, path: str) -> bytes | None:
    """The bytes of `rel` at `commit`, or None if it was not there. `path` is what to call it."""
    if not _git("ls-tree", "--name-only", commit, "./" + rel).strip():
        return None
    data = _git("show", f"{commit}:./{rel}")
    if _is_lfs_pointer(data):
        data = _git("lfs", "smudge", stdin=data)
        if _is_lfs_pointer(data):
            raise ValueError(f"{path} is stored with Git LFS and its earlier version could not be downloaded.")
    return data


def from_git(ref: str, path: str, folder: str) -> str | None:
    """The policy file as it was at `ref`, with its weight files, written into `folder`. None if there was no such file then."""
    commit = _git("rev-parse", "--verify", "--quiet", "--end-of-options", ref + "^{commit}").decode().strip()
    rel = os.path.relpath(path).replace(os.sep, "/")
    if rel.startswith("../"):
        raise ValueError(f"{path} is outside this folder, so git cannot be asked for an earlier version of it.")
    data = _show(commit, rel, path)
    if data is None:
        return None
    out = os.path.join(folder, os.path.basename(path))
    with open(out, "wb") as f:
        f.write(data)
    base = rel.rsplit("/", 1)[0] + "/" if "/" in rel else ""
    for name in external_files(out):                          # as the OLD file names them
        weights = _show(commit, base + name, name)
        if weights is None:
            raise ValueError(f"{path} at {ref} keeps weights in {name}, which is not in that commit.")
        there = os.path.join(folder, name)
        os.makedirs(os.path.dirname(there), exist_ok=True)
        with open(there, "wb") as f:
            f.write(weights)
    return out


# ---------- the check ----------
def gate(model: str, policy: str, obs: str, baseline: str | None = None, baseline_ref: str | None = None,
         runs: int = 600, out_dir: str = "fallcheck_out/gate", workers: int | None = None, render: bool = True,
         progress: bool = True) -> dict:
    """Run both versions on the same conditions and decide. Returns the verdict and what it rests on."""
    if bool(baseline) == bool(baseline_ref):
        raise ValueError("Say what to compare with: --baseline (a policy) or --baseline-ref (a git commit or branch).")
    if os.path.exists(policy):
        with open(policy, "rb") as f:
            if _is_lfs_pointer(f.read(64)):
                raise ValueError(f"{policy} is a Git LFS pointer, not the policy. In GitHub Actions, add 'lfs: true' to actions/checkout.")
    for name in external_files(policy):
        weights = os.path.join(os.path.dirname(os.path.abspath(policy)), name)
        if os.path.isfile(weights):
            with open(weights, "rb") as f:
                if _is_lfs_pointer(f.read(64)):
                    raise ValueError(f"{weights} is a Git LFS pointer, not the weights. In GitHub Actions, add 'lfs: true' to actions/checkout.")
    new_dir, old_dir = os.path.join(out_dir, "new"), os.path.join(out_dir, "old")
    with tempfile.TemporaryDirectory() as tmp:
        if baseline_ref:
            if is_code(policy):
                raise ValueError("--baseline-ref needs a policy file: a Python policy cannot be read from an earlier commit. Use --baseline.")
            baseline = from_git(baseline_ref, policy, tmp)
        new = check(model, policy, obs, runs=runs, out_dir=new_dir, workers=workers, render=render, progress=progress)
        res = {"runs": new.n, "falls_new": new.falls, "new_dir": new_dir, "blew_new": sum(r["blew_up"] for r in new.runs)}
        broken = res["blew_new"] > MAX_BLOWN * new.n
        if broken and (baseline is None or (os.path.exists(policy) and os.path.exists(baseline) and policy_hash(policy) == policy_hash(baseline))):
            return {**res, "verdict": "error"}
        if baseline is None:
            return {**res, "verdict": "nothing to compare"}
        if os.path.exists(policy) and os.path.exists(baseline) and policy_hash(policy) == policy_hash(baseline):
            return {**res, "verdict": "same file"}
        try:
            old = check(model, baseline, obs, runs=runs, out_dir=old_dir, workers=workers, render=False, progress=progress)
        except ValueError as e:
            raise ValueError(f"The earlier version does not run with today's {os.path.basename(obs)}, so the two cannot be "
                             f"compared. If you changed what the policy sees, compare them by hand. The reason: {e}") from e
    blew_old = sum(r["blew_up"] for r in old.runs)
    if broken or blew_old > MAX_BLOWN * old.n:
        return {**res, "blew_old": blew_old, "verdict": "error"}
    a, b = os.path.join(new_dir, "runs.jsonl"), os.path.join(old_dir, "runs.jsonl")
    c = compare(a, b)
    dead = [n for n, changed in new.meta.get("condition_effects", {}).items() if not changed]
    from .compare_page import write_compare_page               # imported here: the page uses this module
    page = write_compare_page(a, b, os.path.join(out_dir, "compare.html"), render=render, names=("new", "old"))
    return {**res, "blew_old": blew_old, "page": page, "not_tested": dead, "falls_old": old.falls, "verdict": decide(c), "comparison": c, "p": sign_test(c["only_a"], c["only_b"]),
            "places": [r for r in by_condition(a, b) if sign_test(*_only(a, b, r)) < ALPHA]}


def _only(path_a: str, path_b: str, row: dict) -> tuple[int, int]:
    """In one slice of one condition: how many runs only the new policy fell in, and only the old one."""
    from .runner import read_runs
    ra, rb = (sorted(read_runs(p)[1], key=lambda r: r["run"]) for p in (path_a, path_b))
    box_hi = read_runs(path_a)[0]["config"]["box"][row["condition"]][1]
    inside = [(x["fell"], y["fell"]) for x, y in zip(ra, rb)
              if row["lo"] <= x["conditions"][row["condition"]] < row["hi"] or (row["hi"] >= box_hi and x["conditions"][row["condition"]] >= row["hi"])]
    return sum(x and not y for x, y in inside), sum(y and not x for x, y in inside)


# ---------- saying it ----------
def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%"


def summary(r: dict) -> str:
    """Markdown for the pull request's page. Plain words first, numbers under them."""
    n, v = r["runs"], r["verdict"]
    tail = ("\n\n<sub>Measured in simulation, inside the test box in your obs.yaml. Fewer falls here does not show that a robot is "
            "safe. Made by [fallcheck](https://github.com/Davuddevelop/fallcheck).</sub>\n")
    blown = [f"{r[key]} of the {who} runs" for key, who in (("blew_new", "new policy's"), ("blew_old", "last version's")) if r.get(key)]
    if v == "error":
        return (f"## fallcheck: could not check, the simulator blew up\n\nNaN or huge values in {' and '.join(blown)}, out of {n} each. "
                f"More than {100 * MAX_BLOWN:g}% of a version's runs blowing up means the simulation, not the policy, was measured, so there "
                "is no verdict. Check the model, its motor gains and the physics step, then run again." + tail)
    if blown:
        tail = (f"\n\n**The simulator blew up** (NaN or huge values) in {' and '.join(blown)}. These are counted as falls; "
                "check the model, its motor gains and the physics step before trusting the comparison.") + tail
    if v == "nothing to compare":
        return (f"## fallcheck: nothing to compare with yet\n\nThis policy file is new, so it was tested but not compared. It fell in "
                f"**{r['falls_new']} of {n}** runs ({_pct(r['falls_new'], n)})." + tail)
    if v == "same file":
        return f"## fallcheck: the policy did not change\n\nIt is the same file as the last version, so there is nothing to compare. It fell in {r['falls_new']} of {n} runs." + tail
    c = r["comparison"]
    title = {"worse": "the new policy falls more", "better": "the new policy falls less", "no difference found": "no difference found"}[v]
    out = [f"## fallcheck: {title}", "", "| | fell | rate |", "|---|---|---|",
           f"| **new** | {c['falls_a']} of {n} | {_pct(c['falls_a'], n)} |", f"| last version | {c['falls_b']} of {n} | {_pct(c['falls_b'], n)} |", "",
           f"Both met the same {n} conditions. In {c['only_a'] + c['only_b']} of them only one fell: the new one {c['only_a']} times, the last "
           f"version {c['only_b']}. " + (f"If they were equally good, luck would give a split this uneven {_often(r['p'])}." if c["only_a"] + c["only_b"] else "")]
    if not c["only_a"] + c["only_b"]:
        out.append(f"\n{no_discordant(n)}")
    elif v == "no difference found":
        out.append(f"\nThat is not proof that they are equal: a change of up to about {max(0.0, 100 * c['diff_hi']):.1f} points for the worse would "
                   "fit these runs too. More runs would narrow it.")
    if r.get("not_tested"):
        out.append(f"\n**Not tested:** {', '.join(r['not_tested'])} had no effect on the simulation.")
    if r["places"]:
        out += ["", "**Where they differ most** (leads to look at, not findings: with this many slices, some stand out by luck)", "",
                "| condition | range | runs | new fell | last version fell |", "|---|---|---|---|---|"]
        for x in sorted(r["places"], key=lambda x: -abs(x["diff"]))[:5]:
            label, unit = LABELS[x["condition"]]
            out.append(f"| {label} | {x['lo']:g} to {x['hi']:g} {unit} | {x['n']} | {x['falls_a']} | {x['falls_b']} |")
    return "\n".join(out) + tail


def _often(p: float) -> str:
    return "less than 1 time in 10,000" if p < 1e-4 else f"about 1 time in {round(1 / p):,}" if p < 0.5 else "most of the time"
