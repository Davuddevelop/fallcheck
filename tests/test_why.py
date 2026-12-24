# `fallcheck why`: one planted mistake, and what it says when there is nothing to undo.
import copy

import mujoco
import pytest
import yaml

import fallcheck.why as why
from conftest import MODEL, OBS, ROOT
from fallcheck.cli import main

POLICY = f"{ROOT}/examples/policy.onnx"


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(why, "SECONDS", 3.0)
    monkeypatch.setattr(why, "SEEDS", 1)


def test_a_wrong_sign_and_scale_is_found_among_the_changes(tmp_path, capsys):
    doc = yaml.safe_load(open(OBS))
    doc["observation"][0]["scale"] = -2.0                          # body turning rate: wrong sign, eight times too strong
    path = tmp_path / "obs.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    assert main(["why", "--model", MODEL, "--policy", POLICY, "--obs", str(path)]) == 1
    said = capsys.readouterr().out
    assert "it falls after" in said and "base_ang_vel: scale -2 -> 0.25" in said and "not proof" in said


def test_a_policy_that_works_gets_no_false_comfort(capsys):
    assert main(["why", "--model", MODEL, "--policy", POLICY, "--obs", OBS]) == 0
    assert "does not prove the wiring" in capsys.readouterr().out


def test_joint_orders_include_the_two_that_simulators_use():
    model = mujoco.MjModel.from_xml_path(MODEL)
    joints = list(yaml.safe_load(open(OBS))["action"]["joints"])
    shuffled = joints[3:6] + joints[:3] + joints[6:]
    orders = why._orders(model, shuffled)
    assert tuple(joints) in orders and tuple(shuffled) not in orders
    by_type = [n for part in ("hip", "thigh", "calf") for n in joints if part in n]
    assert tuple(by_type) in orders


def test_nothing_helps_is_said_plainly():
    r = {"as_is": {"walks": False, "stood": False, "up_s": 0.4, "speed_error": 1.0}, "tried": 5, "kinds": {"sign": 5}, "fixes": []}
    assert "None of them makes it walk" in why.describe(copy.deepcopy(r)) and "the policy itself" in why.describe(r)
