# The Unitree G1 example: fetches the policy and model, then runs 600 pushes.
#   python examples/g1/run.py            (add --no-render to skip the replay GIF)
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if __name__ == "__main__":                      # needed: fallcheck starts worker processes
    import fallcheck  # noqa: F401  before setup imports mujoco: this sets MUJOCO_GL, so the replay draws on headless Linux
    from setup import fetch
    model, policy = fetch()
    os.chdir(os.path.dirname(os.path.dirname(HERE)))
    from fallcheck.cli import main
    sys.exit(main(["run", "--model", os.path.relpath(model), "--policy", os.path.relpath(policy),
                   "--obs", "examples/g1/obs.yaml", "--runs", "600", "--out", "fallcheck_out/g1", *sys.argv[1:]]))
