# The third-party Playground Go1 policy must walk when told to: that is the check that the observation layout is right.
# Skipped unless `python examples/playground_go1/fetch.py` has downloaded the files.
import os

import numpy as np
import pytest

from conftest import ROOT

THIRD = os.path.join(ROOT, "examples", "playground_go1", "third_party")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(THIRD, "onnx", "policy_fp32.onnx")),
                                reason="run examples/playground_go1/fetch.py first")


def test_policy_walks_forward_at_about_the_commanded_speed():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "examples", "playground_go1"))
    from fetch import SHA256
    import hashlib
    for rel, want in SHA256.items():                                   # exactly the tested files
        assert hashlib.sha256(open(os.path.join(THIRD, *rel.split("/")), "rb").read()).hexdigest() == want
    from fallcheck.config import load_config
    from fallcheck.policy import load_policy
    from fallcheck.sim import Env
    from conftest import conditions
    cfg = load_config(os.path.join(ROOT, "examples", "playground_go1", "obs_walk.yaml"))
    env = Env(os.path.join(THIRD, "scene", "scene_mjx_feetonly_flat_terrain.xml"), cfg)
    pol = load_policy(os.path.join(THIRD, "onnx", "policy_fp32.onnx"))
    obs = env.reset(conditions(friction=0.6), 0)
    x0 = env.data.qpos[0]
    for _ in range(env.n_steps):
        obs = env.step(np.asarray(pol(obs)))
    speed = (env.data.qpos[0] - x0) / (env.n_steps * env.dt)
    assert 0.35 < speed < 0.6, speed                                    # measured 0.46 m/s for a 0.5 m/s command
