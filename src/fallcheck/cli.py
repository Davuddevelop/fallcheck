# The command line: fallcheck run | gate | replay | report | compare | inspect | record.
from __future__ import annotations

import argparse
import os
import sys
import traceback

from . import __version__
from ._shell import quote
from .stats import zero_fall_message


def main(argv=None):
    p = argparse.ArgumentParser(prog="fallcheck", description="Measure how often a robot policy falls under a declared test box.")
    p.add_argument("--version", action="version", version=f"fallcheck {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run N episodes and write runs.jsonl, report.md, report.html, worst_fall.gif")
    r.add_argument("--model", required=True, help="MuJoCo MJCF .xml file")
    r.add_argument("--policy", required=True, help=".onnx, TorchScript .pt, or module:function")
    r.add_argument("--obs", required=True, help="YAML with the observation/action layout (and optional test box)")
    r.add_argument("--runs", type=int, default=300)
    r.add_argument("--out", default="fallcheck_out", help="output folder")
    r.add_argument("--seed-sampling", type=int, default=0, help="seed for the sampled conditions")
    r.add_argument("--seed-sim", type=int, default=0, help="seed for the simulator (initial state noise)")
    r.add_argument("--seed-policy", type=int, default=0, help="seed for the policy (action noise, if any)")
    r.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    r.add_argument("--no-render", action="store_true", help="skip the replay GIF")

    g = sub.add_parser("gate", help="is this version worse than the last one? exit code 1 if it falls more, 2 if it could not be checked")
    g.add_argument("--model", required=True, help="MuJoCo MJCF .xml file")
    g.add_argument("--policy", required=True, help="the new version")
    g.add_argument("--obs", required=True, help="YAML with the observation/action layout and the test box, used for both versions")
    g.add_argument("--baseline", help="the last version: a policy file")
    g.add_argument("--baseline-ref", help="or a git commit or branch, to take the same policy file from there")
    g.add_argument("--runs", type=int, default=600)
    g.add_argument("--out", default="fallcheck_out/gate", help="output folder")
    g.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    g.add_argument("--no-render", action="store_true", help="skip the replay GIF")

    q = sub.add_parser("replay", help="re-run one case from runs.jsonl exactly")
    q.add_argument("runs_file"); q.add_argument("--run", type=int, required=True)
    q.add_argument("--gif", help="also render the replay to this GIF file")
    q.add_argument("--model"); q.add_argument("--policy"); q.add_argument("--obs")

    i = sub.add_parser("inspect", help="read a MuJoCo model and list what the obs.yaml needs; optionally write a starter one")
    i.add_argument("--model", required=True, help="MuJoCo MJCF .xml file")
    i.add_argument("--write", help="write a starter obs.yaml to this path (never overwrites an existing file)")

    t = sub.add_parser("report", help="rebuild report.md / report.html from runs.jsonl")
    t.add_argument("runs_file")

    c = sub.add_parser("compare", help="compare two policies run on the SAME conditions (paired)")
    c.add_argument("runs_a"); c.add_argument("runs_b")
    c.add_argument("--out", help="also write the comparison to this text file")
    c.add_argument("--by-condition", action="store_true", help="also compare inside each bin of each condition")
    c.add_argument("--html", help="also write a page to send someone: by push direction, with replays")
    c.add_argument("--no-render", action="store_true", help="with --html: skip the replays")
    c.add_argument("--names", nargs=2, metavar=("FIRST", "SECOND"), help="what to call them, e.g. new old")

    w = sub.add_parser("why", help="it walked in training and falls here: find the one change that makes it walk")
    w.add_argument("--model", required=True, help="MuJoCo MJCF .xml file")
    w.add_argument("--policy", required=True, help=".onnx, TorchScript .pt, or module:function")
    w.add_argument("--obs", required=True, help="YAML with the observation/action layout")

    n = sub.add_parser("chain", help="one network feeds another: does the first give what the second was trained on?")
    n.add_argument("first", help="the network whose outputs are passed on (.onnx or TorchScript .pt)")
    n.add_argument("second", help="the network that receives them")
    n.add_argument("--at", type=int, required=True, help="the second network's input number where they go in, counting from 0")

    m = sub.add_parser("import", help="build obs.yaml and the model from a deploy.yaml, or from an .onnx exported by mjlab")
    m.add_argument("deploy", metavar="deploy.yaml|policy.onnx",
                   help="params/deploy.yaml from the training run, or an .onnx that carries its own setup")
    m.add_argument("--model", required=True, help="the robot's own MuJoCo .xml, for example go2.xml")
    m.add_argument("--policy", help=".onnx: run it once with nothing done to it, to check the wiring")
    m.add_argument("--out", default="fallcheck_import")
    m.add_argument("--command", nargs=3, type=float, default=(0.5, 0.0, 0.0), metavar=("VX", "VY", "TURN"))
    m.add_argument("--timestep", type=float, default=0.005, help="physics step used in training, seconds")
    m.add_argument("--motor-order", help="joint names in motor order, comma separated (Unitree quadrupeds are known)")
    m.add_argument("--rate", type=float, help="from an .onnx only: control steps per second (the file does not say; default 50)")
    m.add_argument("--gait-period", type=float, help="from an .onnx only: seconds per step cycle, if the policy reads a clock")

    k = sub.add_parser("record", help="check a runs.jsonl against the record format; --share writes a copy safe to send")
    k.add_argument("runs_file")
    k.add_argument("--share", help="write a copy to this path with local file paths removed")

    a = p.parse_args(argv)
    try:
        return {"run": _run, "gate": _gate, "replay": _replay, "report": _report, "compare": _compare, "inspect": _inspect, "record": _record, "import": _import, "why": _why, "chain": _chain}[a.cmd](a)
    except Exception as e:
        # Never let a crash leave with exit code 1: for `gate` that means "the new policy falls more".
        if os.environ.get("FALLCHECK_DEBUG"):
            traceback.print_exc()
        if isinstance(e, (ValueError, FileNotFoundError, ImportError)):        # our own messages, written to be read
            print(f"error: {e}", file=sys.stderr)
        else:
            first = (str(e).strip().splitlines() or [""])[0]
            print(f"error: {type(e).__name__}: {first} (set FALLCHECK_DEBUG=1 to see the traceback)", file=sys.stderr)
        return 2


def _why(a) -> int:
    from .why import describe, find_why
    show = sys.stderr.isatty()
    r = find_why(a.model, a.policy, a.obs,
                 progress=(lambda k, n: print(f"\r  {k}/{n} changes tried", end="", file=sys.stderr, flush=True)) if show else None)
    if show:
        print("\r" + " " * 40 + "\r", end="", file=sys.stderr)
    print(describe(r))
    return 0 if r["as_is"]["walks"] else 1


def _chain(a) -> int:
    from .memory import chain, describe_chain
    r = chain(a.first, a.second, a.at)
    print(describe_chain(r))
    return 0 if r["fits"] else 1


def _import(a) -> int:
    from .importer import import_deploy, import_onnx, quiet_run
    order = [j.strip() for j in a.motor_order.split(",")] if a.motor_order else None
    if a.deploy.lower().endswith(".onnx"):
        if order:
            raise ValueError("--motor-order is for a deploy.yaml: an .onnx names its joints itself.")
        a.policy = a.policy or a.deploy
        r = import_onnx(a.deploy, a.model, a.out, command=a.command, timestep=a.timestep, rate_hz=a.rate, gait_period=a.gait_period)
    else:
        if a.rate is not None or a.gait_period is not None:
            raise ValueError("--rate and --gait-period are for an .onnx: a deploy.yaml says both itself.")
        r = import_deploy(a.deploy, a.model, a.out, command=a.command, timestep=a.timestep, motor_order=order)
    print(f"Wrote: {r['obs']}, {r['model']}")
    paths = f"--model {quote(r['model'])} --policy {quote(a.policy or 'your.onnx')} --obs {quote(r['obs'])}"
    for note in r["notes"]:
        print(f"note: {note}")
    if a.policy:
        q = quiet_run(r["model"], r["obs"], a.policy)
        if q["blew_up"]:
            print("With no push, the simulation blew up (NaN or huge values). Check the model, its motor gains and --timestep.")
            return 1
        print(f"With no push, in {q['seconds']:g} s it {'FELL' if q['fell'] else 'stayed up'}, and moved "
              f"{q['forward_m']:.1f} m forwards, {q['left_m']:.1f} m left (asked: {a.command[0]:g} m/s forwards).")
        if q["fell"]:
            print("It falls with nothing done to it, so do not trust a fall rate yet. To look for the cause:")
            print(f"  fallcheck why {paths}")
            return 1
    print(f"\nNext:  fallcheck run {paths}")
    return 0


def _push_note(obs: str) -> None:
    """A push is switched on for whole control steps, so a window that is not a whole number of them applies more or less
    than was asked (docs/how-it-works.md). Say so, and say what to write instead."""
    from .config import load_config
    cfg = load_config(obs)
    steps = cfg.push_window_s * cfg.rate_hz
    if abs(steps - round(steps)) > 1e-9:
        print(f"note: the push window ({cfg.push_window_s:g} s) is not a whole number of control steps, so the push applied can differ "
              f"from the push requested. To make them equal, add to your YAML:  push: {{window_s: {max(1, round(steps)) / cfg.rate_hz:g}}}",
              file=sys.stderr)


def _run(a) -> int:
    from .runner import check
    _push_note(a.obs)
    res = check(a.model, a.policy, a.obs, runs=a.runs, out_dir=a.out, seed_sampling=a.seed_sampling,
                seed_sim=a.seed_sim, seed_policy=a.seed_policy, workers=a.workers, render=not a.no_render)
    lo, hi = res.interval
    print(f"\n{res.falls} {'fall' if res.falls == 1 else 'falls'} in {res.n} {'run' if res.n == 1 else 'runs'} = {100 * res.rate:.1f}%   (95% Wilson interval {100 * lo:.1f}% to {100 * hi:.1f}%)")
    if res.falls == 0:
        print(zero_fall_message(res.n))
    blown = sum(bool(r.get("blew_up")) for r in res.runs)
    if blown:
        from .report import blown_text
        print("WARNING: " + blown_text(blown))
    print("This is a measured rate inside the declared test box, in simulation. It is not a safety proof.")
    written = [f for f in res.files if os.path.exists(f)]
    print("Wrote: " + ", ".join(written))
    if not any(f.endswith("worst_fall.gif") for f in written):
        print("No replay GIF was written" + (" (--no-render)." if a.no_render else " (it could not be rendered, see the warning above)."))
    runs_file = os.path.join(a.out, "runs.jsonl")
    print(f"\nOpen the report:   {os.path.join(a.out, 'report.html')}")
    fallen = sorted((r for r in res.runs if r["fell"]), key=lambda r: r["fall_time"])
    if fallen:
        print(f"Replay a fall:     fallcheck replay {quote(runs_file)} --run {fallen[0]['run']} --gif fall.gif")
    return 0


def _gate(a) -> int:
    from .gate import gate, summary
    _push_note(a.obs)
    r = gate(a.model, a.policy, a.obs, baseline=a.baseline, baseline_ref=a.baseline_ref, runs=a.runs, out_dir=a.out,
             workers=a.workers, render=not a.no_render)
    text = summary(r)
    with open(os.path.join(a.out, "gate.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):                  # GitHub shows this file on the check's page
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    print("\n" + text.split("\n\n<sub>")[0].replace("**", "").replace("## ", ""))
    print("\nThis compares the versions inside the declared box, in simulation. It does not show that a robot is safe.")
    print(f"Open the report:   {os.path.join(r['new_dir'], 'report.html')}")
    if r.get("page"):
        print(f"New against old:   {r['page']}")
    return 2 if r["verdict"] == "error" else 1 if r["verdict"] == "worse" else 0


def _replay(a) -> int:
    from .replay import replay_case
    res, same = replay_case(a.runs_file, a.run, a.model, a.policy, a.obs, a.gif)
    print(f"run {a.run}: fell={res.fell} fall_time={res.fall_time} max_tilt={res.max_tilt_deg:.2f} deg "
          f"delivered_impulse={res.delivered_impulse:.4f} N*s (requested {res.requested_impulse:.4f})")
    print("reproduced exactly: " + ("YES (bit for bit)" if same else "NO - results differ from runs.jsonl "
          "(different MuJoCo/onnxruntime version, machine, or changed files?)"))
    return 0 if same else 1


def _compare(a) -> int:
    from .compare import by_condition, compare, format_by_condition, format_comparison
    names = tuple(a.names) if a.names else None
    text = format_comparison(compare(a.runs_a, a.runs_b), names)
    if a.by_condition:
        text += "\n" + format_by_condition(by_condition(a.runs_a, a.runs_b))
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    if a.html:
        from .compare_page import write_compare_page
        print(f"\nPage: {write_compare_page(a.runs_a, a.runs_b, a.html, render=not a.no_render, names=names or ('A', 'B'))}")
    return 0


def _inspect(a) -> int:
    from .inspect_model import describe, inspect_model, starter_yaml
    info = inspect_model(a.model)
    print(describe(info))
    if a.write:
        if os.path.exists(a.write):
            raise ValueError(f"{a.write} already exists; choose another name so nothing is overwritten.")
        with open(a.write, "w") as f:
            f.write(starter_yaml(info))
        print(f"\nWrote {a.write}. It is a starting point, not a verified layout.")
    return 0


def _record(a) -> int:
    from .record import share_copy, validate
    bad, warn = validate(a.runs_file)
    for w in warn:
        print("warning: " + w)
    for b in bad:
        print("problem: " + b)
    if bad:
        return 1
    print("record is valid: runs are uniform samples of the declared box, in simulation.")
    if a.share:
        print("Wrote " + share_copy(a.runs_file, a.share) + ". Read it before you send it; it still names your files by name.")
    return 0


def _report(a) -> int:
    from .report import regenerate
    out = regenerate(a.runs_file)
    print(f"Wrote {os.path.join(out, 'report.md')} and report.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
