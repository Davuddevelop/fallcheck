# A policy that fallcheck did not train: a MuJoCo Playground Go1 walking policy by a third party, trained with JAX/Brax.
#   python examples/playground_go1/run.py            (downloads the files first; add --no-render to skip the GIF)
# 1. Layout check: command it to walk at 0.5 m/s with no push. If the observation layout were wrong it would not walk.
# 2. The same 300 conditions with the command at zero (stand) and at 0.5 m/s (walk), in the wider test box.
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def layout_check(model, policy, obs_file):
    from fallcheck.config import load_config
    from fallcheck.policy import load_policy
    from fallcheck.sampling import Conditions
    from fallcheck.sim import Env
    env = Env(model, load_config(obs_file))
    pol = load_policy(policy)
    obs = env.reset(Conditions(push_impulse=0.0, push_yaw_deg=0.0, push_time=1.0, slope_deg=0.0, payload_kg=0.0,
                               friction=0.6, motor_weakness_pct=0.0), 0)
    x0 = env.data.qpos[0]
    for _ in range(env.n_steps):
        obs = env.step(np.asarray(pol(obs)))
    seconds = env.n_steps * env.dt
    print(f"layout check: commanded 0.5 m/s forward, moved {(env.data.qpos[0] - x0) / seconds:.2f} m/s over {seconds:.0f} s, no push")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    os.chdir(ROOT)
    from fetch import fetch
    from fallcheck.cli import main
    third = os.path.relpath(fetch(), ROOT)
    model = os.path.join(third, "scene", "scene_mjx_feetonly_flat_terrain.xml")
    policy = os.path.join(third, "onnx", "policy_fp32.onnx")
    flag = ["--no-render"] if "--no-render" in sys.argv else []
    layout_check(model, policy, "examples/playground_go1/obs_walk.yaml")
    for name in ("stand", "walk"):
        print(f"\n--- command: {name} ---")
        code = main(["run", "--model", model, "--policy", policy, "--obs", f"examples/playground_go1/obs_{name}.yaml",
                     "--runs", "300", "--out", f"fallcheck_out/playground_go1_{name}", *flag])
        if code:
            sys.exit(code)
