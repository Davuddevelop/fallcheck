# One action scale per joint, the two-number walking clock, and `why` saying a layout does not fit.
import math

import mujoco
import numpy as np
import pytest
import yaml

import fallcheck.why as why
from conftest import MODEL, OBS, ROOT, conditions
from fallcheck.cli import main
from fallcheck.config import load_config
from fallcheck.importer import import_deploy, read_deploy
from fallcheck.sim import Env
from test_import import deploy

POLICY = f"{ROOT}/examples/policy.onnx"
JOINTS = list(yaml.safe_load(open(OBS))["action"]["joints"])
SCALES = [round(0.1 + 0.02 * i, 2) for i in range(12)]


def layout(tmp_path, scale=None, terms=(), command=None, name="obs.yaml"):
    doc = yaml.safe_load(open(OBS))
    if scale is not None:
        doc["action"]["scale"] = scale
    if command is not None:
        doc["observation"].append({"term": "command", "value": command})
    doc["observation"] += list(terms)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return str(path)


def targets(cfg, action):
    env = Env(MODEL, cfg)
    env.reset(conditions(), 0)
    env.step(action)
    return env.data.ctrl[env.act] - env.default


def test_each_joint_gets_its_own_action_scale(tmp_path):
    by_name = load_config(layout(tmp_path, dict(zip(JOINTS, SCALES))))
    as_list = load_config(layout(tmp_path, SCALES, name="list.yaml"))
    assert by_name.action_scale == as_list.action_scale == SCALES and by_name.hash == as_list.hash
    assert targets(by_name, np.ones(12)) == pytest.approx(SCALES)


def test_one_number_is_written_and_fingerprinted_as_before(tmp_path):
    base = load_config(OBS)
    assert base.hash == "b036ef04e30e" and base.action_scale == yaml.safe_load(open(OBS))["action"]["scale"]
    same = load_config(layout(tmp_path, [base.action_scale] * 12))
    assert same.hash == base.hash and same.action_scale == base.action_scale


@pytest.mark.parametrize("scale,says", [([0.25] * 11, "11 numbers for 12 joints"), ({JOINTS[0]: 0.25}, "must name exactly")])
def test_a_scale_that_does_not_cover_the_joints_is_refused(tmp_path, scale, says):
    with pytest.raises(ValueError, match=says):
        load_config(layout(tmp_path, scale))


def test_the_two_number_clock(tmp_path):
    term = {"term": "gait_phase", "period": 0.6}
    cfg = load_config(layout(tmp_path, terms=[term], command=[0.5, 0.0, 0.0]))
    env = Env(MODEL, cfg)
    obs = env.reset(conditions(), 0)
    assert cfg.obs_dim == 47 and obs[-2:] == pytest.approx([0.0, 1.0])
    for k in range(1, 46):                      # mjlab: sin and cos of (steps * dt) mod period, as a share of the period
        obs = env.step(np.zeros(12))
        share = (k * env.dt) % 0.6 / 0.6
        assert obs[-2:] == pytest.approx([math.sin(2 * math.pi * share), math.cos(2 * math.pi * share)], abs=1e-6)
    still = Env(MODEL, load_config(layout(tmp_path, terms=[term], command=[0.0, 0.0, 0.0])))
    assert list(still.reset(conditions(), 0)[-2:]) == [0.0, 0.0] == list(still.step(np.zeros(12))[-2:])
    four = load_config(layout(tmp_path, terms=[{"term": "gait_phase", "freq_hz": 1.4}]))
    assert four.obs_dim == 46 and four.gait_period_s == 0


@pytest.mark.parametrize("term,says", [({"term": "gait_phase", "period": 0.6, "freq_hz": 1.4}, "not both"),
                                       ({"term": "gait_phase", "period": 0}, "seconds"),
                                       ({"term": "gait_phase"}, "freq_hz")])
def test_a_wrong_clock_is_refused(tmp_path, term, says):
    with pytest.raises(ValueError, match=says):
        load_config(layout(tmp_path, terms=[term]))


def test_import_reads_per_joint_scales_and_the_clock(tmp_path):
    path = deploy(tmp_path)
    doc = yaml.safe_load(open(path))
    doc["actions"]["JointPositionAction"]["scale"] = SCALES
    doc["observations"]["gait_phase"] = {"params": {"period": 0.6}, "scale": [1.0, 1.0]}
    open(path, "w").write(yaml.safe_dump(doc, sort_keys=False))
    s = read_deploy(path)
    r = import_deploy(path, MODEL, str(tmp_path / "out"))
    cfg = load_config(r["obs"])
    assert cfg.action_scale == SCALES and cfg.joint_names == s["joints"] and cfg.gait_period_s == 0.6 and cfg.obs_dim == 47
    doc["actions"]["JointPositionAction"]["scale"] = SCALES[:3]
    open(path, "w").write(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ValueError, match="3 numbers for 12 joints"):
        read_deploy(path)


def test_why_changes_per_joint_scales_with_their_joints(tmp_path):
    model = mujoco.MjModel.from_xml_path(MODEL)
    doc = yaml.safe_load(open(layout(tmp_path, SCALES)))
    changes = why._changes(doc, model)
    scaled = [c for c in changes if c[0] == "action scale"]
    assert "every joint's action scale x 2" in [c[1] for c in scaled]
    d = yaml.safe_load(open(layout(tmp_path, SCALES)))
    next(c for c in changes if c[0] == "joint order")[2](d)          # reorder: each scale stays with its joint
    assert d["action"]["scale"] == dict(zip(JOINTS, SCALES)) and list(d["action"]["joints"]) != JOINTS
    d = yaml.safe_load(open(layout(tmp_path, SCALES)))
    next(c for c in scaled if c[1].endswith("x 2"))[2](d)
    assert d["action"]["scale"][JOINTS[1]] == pytest.approx(2 * SCALES[1])


def test_why_says_that_a_layout_does_not_fit_the_policy(tmp_path, capsys):
    path = layout(tmp_path, command=[0.0, 0.0, 0.0])
    assert main(["why", "--model", MODEL, "--policy", POLICY, "--obs", path]) == 2
    assert "Size mismatch: the policy expects 42 inputs" in capsys.readouterr().err
    (tmp_path / "picky.py").write_text("def policy(obs):\n    assert obs.size == 42, 'wants 42'\n    return obs[:12]\n")
    import sys
    sys.path.insert(0, str(tmp_path))
    try:
        assert main(["why", "--model", MODEL, "--policy", "picky:policy", "--obs", path]) == 2
    finally:
        sys.path.remove(str(tmp_path))
    assert "The policy failed on a 45-value observation" in capsys.readouterr().err


def test_import_says_when_a_motor_has_no_torque_limit(tmp_path):
    model = tmp_path / "free.xml"
    text = open(MODEL).read()
    assert 'forcerange="-6 6"' in text
    model.write_text(text.replace('forcerange="-6 6"', ""))
    assert any("no torque limit" in n for n in import_deploy(deploy(tmp_path), str(model), str(tmp_path / "out"))["notes"])
    assert not any("torque limit" in n for n in import_deploy(deploy(tmp_path), MODEL, str(tmp_path / "out2"))["notes"])
