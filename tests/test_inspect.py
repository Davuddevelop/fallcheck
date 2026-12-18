# `fallcheck inspect` must describe a model correctly and write a starter YAML that fallcheck itself accepts.
import os

import pytest

from conftest import MODEL, ROOT
from fallcheck.config import load_config
from fallcheck.inspect_model import inspect_model, starter_yaml
from fallcheck.sim import Env
from fallcheck.cli import main


def test_inspect_finds_base_and_joints():
    info = inspect_model(MODEL)
    assert len(info["bases"]) == 1 and info["has_floor"]
    assert len(info["joints"]) == 12 and all(j["actuators"] == 1 for j in info["joints"])


def test_starter_yaml_is_accepted_by_fallcheck(tmp_path):
    path = tmp_path / "obs.yaml"
    path.write_text(starter_yaml(inspect_model(MODEL)))
    cfg = load_config(str(path), allow_unconfirmed=True)
    assert cfg.n_actions == 12 and cfg.obs_dim == 42
    Env(MODEL, cfg)                       # the base body, joints and actuators all resolve in the model


def test_write_never_overwrites(tmp_path, capsys):
    path = tmp_path / "obs.yaml"
    path.write_text("keep me")
    assert main(["inspect", "--model", MODEL, "--write", str(path)]) == 2
    assert path.read_text() == "keep me"


def test_model_without_free_base_is_explained(tmp_path):
    xml = tmp_path / "fixed.xml"
    xml.write_text('<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body><geom size=".1"/></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="free joint"):
        inspect_model(str(xml))


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "examples/go1/menagerie")), reason="run examples/go1/setup.sh first")
def test_inspect_go1_matches_the_hand_written_layout(tmp_path):
    go1 = os.path.join(ROOT, "examples/go1/menagerie/unitree_go1/scene.xml")
    info = inspect_model(go1)
    assert info["bases"] == ["trunk"] and len(info["joints"]) == 12
    hand = load_config(os.path.join(ROOT, "examples/go1/obs.yaml"))
    by_name = {j["name"]: j["default"] for j in info["joints"]}
    for name, angle in zip(hand.joint_names, hand.default_pos):
        assert by_name[name] == pytest.approx(angle, abs=1e-6)


def test_starter_file_refuses_to_run_until_order_is_confirmed(tmp_path):
    path = tmp_path / "obs.yaml"
    text = starter_yaml(inspect_model(MODEL))
    path.write_text(text)
    with pytest.raises(ValueError, match="not been confirmed"):
        load_config(str(path))
    path.write_text(text.replace("confirmed_order: false", "confirmed_order: true"))
    assert load_config(str(path)).n_actions == 12


def test_hand_written_layouts_still_load():
    load_config(os.path.join(ROOT, "examples", "obs.yaml"))
    load_config(os.path.join(ROOT, "examples", "obs_wide_box.yaml"))
