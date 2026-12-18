# Checks for the Unitree Go1 example (examples/go1). They are skipped unless examples/go1/setup.sh has been run,
# because the Menagerie model files are not part of this repository.
import os

import mujoco
import numpy as np
import pytest

from fallcheck.config import load_config
from fallcheck.sampling import Conditions
from fallcheck.sim import Env

HERE = os.path.dirname(__file__)
MODEL = os.path.join(HERE, "..", "examples", "go1", "menagerie", "unitree_go1", "scene.xml")
OBS = os.path.join(HERE, "..", "examples", "go1", "obs.yaml")

pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="run examples/go1/setup.sh first")

HOME = {"hip": 0.0, "thigh": 0.9, "calf": -1.8}


def test_policy_output_order_is_mapped_by_joint_name():
    cfg = load_config(OBS)
    env = Env(MODEL, cfg)
    m = env.model
    # The YAML order is FL, FR, RL, RR; the model's own order is different (FR first), so a positional
    # mapping would send the wrong command to the wrong leg.
    native = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    assert native[:3] == ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"]
    assert list(cfg.joint_names)[:3] == ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"]
    for i, name in enumerate(cfg.joint_names):
        joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert m.actuator_trnid[env.act[i], 0] == joint      # action i drives the actuator of joint `name`
        assert env.qadr[i] == m.jnt_qposadr[joint]           # and observation i reads that same joint


def test_default_stance_is_the_models_home_keyframe():
    cfg = load_config(OBS)
    m = mujoco.MjModel.from_xml_path(MODEL)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    for name, angle in zip(cfg.joint_names, cfg.default_pos):
        joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert m.key_qpos[key][m.jnt_qposadr[joint]] == pytest.approx(angle)
        assert angle == HOME[name.split("_")[1]]


def test_zero_action_stands_still_on_flat_ground():
    cfg = load_config(OBS)
    env = Env(MODEL, cfg)
    env.reset(Conditions(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0), sim_seed=0)
    for _ in range(100):
        env.step(np.zeros(12))
    assert not env.is_down()
    assert 0.24 < env.height() < 0.29       # measured standing height is about 0.265 m
