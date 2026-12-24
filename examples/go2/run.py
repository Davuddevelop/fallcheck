# The Unitree Go2 with a load on its back: an older and a newer walking policy, on the same pushes and loads.
#   python examples/go2/run.py            (add --no-render to skip the replay GIFs)
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from setup import fetch, model_path, policy_path  # noqa: E402

if __name__ == "__main__":
    fetch()
    os.chdir(ROOT)
    from fallcheck.cli import main
    flag = ["--no-render"] if "--no-render" in sys.argv else []
    for version in ("new", "old"):
        print(f"\n--- the {version} policy ---")
        code = main(["run", "--model", os.path.relpath(model_path(version), ROOT), "--policy", os.path.relpath(policy_path(version), ROOT),
                     "--obs", f"examples/go2/obs_{version}.yaml", "--runs", "600", "--out", f"fallcheck_out/go2_{version}", *flag])
        if code:
            sys.exit(code)
    print("\n--- A is the new policy, B is the old one ---")
    sys.exit(main(["compare", "--by-condition", "--html", "fallcheck_out/go2_compare.html", "--names", "new", "old", *flag,
                   "fallcheck_out/go2_new/runs.jsonl", "fallcheck_out/go2_old/runs.jsonl"]))
