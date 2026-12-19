# The Unitree Go1 example on Windows, macOS or Linux: downloads the model (needs git), checks the example policy and a
# do-nothing baseline in the wider test box, then compares them on identical conditions.
#   python examples/go1/run.py            (add --no-render to skip the replay GIF)
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"      # the Menagerie commit this example was tested with (same as setup.sh)


def fetch_model() -> str:
    folder = os.path.join(HERE, "menagerie")
    git = lambda *a: subprocess.run(["git", *a], check=True)
    if not os.path.isdir(os.path.join(folder, ".git")):
        git("clone", "--quiet", "--filter=blob:none", "--no-checkout", "https://github.com/google-deepmind/mujoco_menagerie", folder)
        git("-C", folder, "sparse-checkout", "set", "unitree_go1")
    git("-C", folder, "checkout", "--quiet", COMMIT)
    return os.path.join(folder, "unitree_go1", "scene.xml")


if __name__ == "__main__":
    os.chdir(ROOT)
    from fallcheck.cli import main
    model = os.path.relpath(fetch_model(), ROOT)
    obs = "examples/go1/obs_wide_box.yaml"
    flag = ["--no-render"] if "--no-render" in sys.argv else []
    for policy, out, extra in (("examples/go1/policy.onnx", "fallcheck_out/go1_policy", flag),
                               ("examples.policies:zero", "fallcheck_out/go1_zero", ["--no-render"])):
        code = main(["run", "--model", model, "--policy", policy, "--obs", obs, "--runs", "600", "--out", out, *extra])
        if code:
            sys.exit(code)
    sys.exit(main(["compare", "fallcheck_out/go1_policy/runs.jsonl", "fallcheck_out/go1_zero/runs.jsonl"]))
