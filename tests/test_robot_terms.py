# Observation terms for walking robots (a gait clock, joints read but not driven), explicit contact pairs, and a keyframe start.
import math
import os

import numpy as np
import pytest
import yaml

from conftest import MODEL, OBS, conditions
from fallcheck.config import load_config
from fallcheck.sim import Env

ARMS = ["RL_hip_joint", "RR_hip_joint"]          # stand-ins: joints a term reads that the action need not list


def config(tmp_path, extra=(), **sections):
    doc = yaml.safe_load(open(OBS))
    doc["observation"] += list(extra)
    doc.update(sections)
    p = tmp_path / "obs.yaml"
    p.write_text(yaml.safe_dump(doc))
    return load_config(str(p))


def test_older_configs_keep_their_fingerprint():
    assert not {"keyframe", "body"} & set(load_config(OBS).resolved["robot"]) | set(load_config(OBS).resolved["fall"]) - {"tilt_deg", "min_height", "grace_s"}


def test_joints_a_term_names_are_read_from_their_own_default(tmp_path):
    base = load_config(OBS).obs_dim
    cfg = config(tmp_path, [{"term": "joint_pos", "joints": {ARMS[0]: 0.1, ARMS[1]: -0.1}}, {"term": "joint_vel", "joints": ARMS}])
    assert cfg.obs_dim == base + 4 and "joint_pos(2) + joint_vel(2)" in cfg.describe_obs()
    env = Env(MODEL, cfg)
    obs = env.reset(conditions(), 0)
    q = env.data.qpos[[env.model.joint(n).qposadr[0] for n in ARMS]]
    assert np.allclose(obs[base:base + 2], q - [0.1, -0.1], atol=1e-6)
    with pytest.raises(ValueError, match="no_such_joint"):
        Env(MODEL, config(tmp_path, [{"term": "joint_vel", "joints": ["no_such_joint"]}]))


def test_gait_clock_turns_while_walking_and_holds_while_standing(tmp_path):
    walk = config(tmp_path, [{"term": "command", "value": [0.5, 0, 0]}, {"term": "gait_phase", "freq_hz": 2.5}])
    env = Env(MODEL, walk)
    first = env.reset(conditions(), 0)[-4:]
    assert np.allclose(first, [1, -1, 0, 0], atol=1e-6)                       # phases 0 and pi
    for _ in range(5):                                                        # 0.1 s of a 2.5 Hz step: a quarter turn
        last = env.step(np.zeros(walk.n_actions))[-4:]
    assert np.allclose(last, [0, 0, 1, -1], atol=1e-5)
    stand = Env(MODEL, config(tmp_path, [{"term": "command", "value": [0, 0, 0]}, {"term": "gait_phase", "freq_hz": 2.5}]))
    assert np.allclose(stand.reset(conditions(), 0)[-4:], [-1, -1, 0, 0], atol=1e-6)
    assert np.allclose(stand.step(np.zeros(walk.n_actions))[-4:], [-1, -1, 0, 0], atol=1e-6)
    for bad in ({"term": "gait_phase"}, {"term": "gait_phase", "freq_hz": 0}, {"term": "gait_phase", "freq_hz": "fast"}):
        with pytest.raises(ValueError, match="freq_hz"):
            config(tmp_path, [bad])


def test_floor_friction_reaches_contacts_listed_as_pairs(tmp_path):
    """A model that lists its contacts as <pair> ignores the geoms' friction, so the setting used to do nothing."""
    xml = open(MODEL).read().replace("</mujoco>", '<contact><pair geom1="floor" geom2="FL_foot" friction="0.6 0.6 0.005 0.0001 0.0001"/></contact></mujoco>')
    path = tmp_path / "pairs.xml"
    path.write_text(xml)
    env = Env(str(path), load_config(OBS))
    for mu in (0.5, 0.9):
        env.reset(conditions(friction=mu), 0)
        assert np.allclose(env.model.pair_friction[0, :2], mu)


def test_push_and_tilt_can_name_their_body_and_a_keyframe_holds_the_rest(tmp_path):
    cfg = config(tmp_path, robot={"base_body": "torso", "init_height": 0.25}, push={"body": "FL_thigh"}, fall={"body": "FL_calf"})
    env = Env(MODEL, cfg)
    env.reset(conditions(push_impulse=1.0, push_time=0.0), 0)
    env.step(np.zeros(cfg.n_actions))
    assert env.data.xfrc_applied[env.model.body("FL_thigh").id, 0] > 0 and env.tilt_deg() >= 0
    with pytest.raises(ValueError, match="keyframe"):
        Env(MODEL, config(tmp_path, robot={"base_body": "torso", "keyframe": "nope"}))


G1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "g1")


@pytest.mark.skipif(not os.path.exists(os.path.join(G1, "third_party", "policy.onnx")), reason="run examples/g1/setup.py to fetch the G1")
def test_g1_policy_walks_when_nothing_pushes_it():
    from fallcheck.policy import load_policy
    cfg = load_config(os.path.join(G1, "obs.yaml"))
    env = Env(os.path.join(G1, "third_party", "menagerie", "unitree_g1", "fallcheck_g1.xml"), cfg)
    pol = load_policy(os.path.join(G1, "third_party", "policy.onnx"))
    obs = env.reset(conditions(friction=0.6), 0)
    assert obs.shape == (89,)
    for _ in range(300):
        obs = env.step(pol(obs))
    assert not env.is_down() and env.data.qpos[0] > 2.0               # 6 s at 0.5 m/s: it went about 3 m


GO2 = os.path.join(os.path.dirname(G1), "go2")


def test_the_two_go2_configs_test_the_same_box():
    old, new = (load_config(os.path.join(GO2, f"obs_{v}.yaml")) for v in ("old", "new"))
    for part in ("box", "episode", "fall", "push", "control", "init_noise"):
        assert old.resolved.get(part) == new.resolved.get(part), part
    assert old.joint_names == new.joint_names and old.obs_dim == new.obs_dim == 45


@pytest.mark.skipif(not os.path.exists(os.path.join(GO2, "third_party", "new", "policy.onnx")), reason="run examples/go2/setup.py to fetch the Go2")
@pytest.mark.parametrize("version", ["old", "new"])
def test_go2_policies_walk_with_a_load(version):
    from fallcheck.policy import load_policy
    env = Env(os.path.join(GO2, "third_party", "menagerie", "unitree_go2", f"fallcheck_{version}.xml"),
              load_config(os.path.join(GO2, f"obs_{version}.yaml")))
    pol = load_policy(os.path.join(GO2, "third_party", version, "policy.onnx"))
    obs = env.reset(conditions(payload_kg=5.0), 0)
    for _ in range(300):
        obs = env.step(pol(obs))
    assert not env.is_down() and env.data.qpos[0] > 2.0               # 6 s at 0.5 m/s
