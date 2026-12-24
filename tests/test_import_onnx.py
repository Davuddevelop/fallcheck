# Importing from the setup stored inside an .onnx file: the keys mjlab writes, the notes and the refusals.
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from conftest import MODEL
from fallcheck.cli import main
from fallcheck.config import load_config
from fallcheck.importer import UNITREE_QUAD, import_onnx, read_onnx

SCALES = [0.25, 0.3, 0.4] * 4
DEFAULT = [0.1, 0.8, -1.5] * 4
csv = lambda values: ",".join(f"{v:.3f}" for v in values)


def tiny(tmp_path, obs=45, name="p.onnx", **change):
    """obs -> 12 zeros, carrying the setup the way mjlab writes it. A key changed to None is left out."""
    meta = {"run_path": "local", "joint_names": ",".join(UNITREE_QUAD), "joint_stiffness": csv([20, 30, 40] * 4),
            "joint_damping": csv([1, 1.5, 2] * 4), "default_joint_pos": csv(DEFAULT), "command_names": "twist",
            "observation_names": "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command",
            "action_scale": csv(SCALES), **change}
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "w"], ["actions"])], "g",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 12])],
        [numpy_helper.from_array(np.zeros((obs, 12), dtype=np.float32), "w")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    for k, v in meta.items():
        if v is not None:
            model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))
    path = str(tmp_path / name)
    onnx.save(model, path)
    return path


def test_the_file_gives_joints_gains_scales_and_terms(tmp_path):
    r = import_onnx(tiny(tmp_path), MODEL, str(tmp_path / "out"), command=(0.3, 0.0, 0.1))
    cfg = load_config(r["obs"])
    assert cfg.joint_names == UNITREE_QUAD and cfg.default_pos == DEFAULT and cfg.action_scale == SCALES
    assert [t for t, _ in cfg.obs_terms] == ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "last_action", "command"]
    assert cfg.obs_dim == 45 and cfg.command == [0.3, 0.0, 0.1] and cfg.rate_hz == 50
    import mujoco
    a = mujoco.MjModel.from_xml_path(r["model"]).actuator("FL_calf_joint")
    assert a.gainprm[0] == 40 and a.biasprm[2] == -2


def test_what_the_file_does_not_say_is_printed(tmp_path):
    notes = " ".join(import_onnx(tiny(tmp_path), MODEL, str(tmp_path / "out"))["notes"])
    for words in ("observation scales", "past steps", "control rate", "physics step", "torque limits", "action offset", "3 decimals"):
        assert words in notes


def test_a_joint_without_armature_is_said(tmp_path):
    bare = tmp_path / "bare.xml"
    text = open(MODEL).read()
    assert 'armature="0.01"' in text
    bare.write_text(text.replace('armature="0.01"', ""))
    assert any("no armature" in n for n in import_onnx(tiny(tmp_path), str(bare), str(tmp_path / "a"))["notes"])
    assert not any("armature (motor" in n for n in import_onnx(tiny(tmp_path), MODEL, str(tmp_path / "b"))["notes"])


def test_a_newer_file_that_says_more_is_read(tmp_path):
    path = tiny(tmp_path, observation_terms_scale="0.250,1.000;1.000;1.000,1.000,0.050,1.000,1.000",
                observation_terms_history_length="5,0,0,0,0,0", observation_terms_clip="-inf;inf," * 5 + "-1.000;1.000")
    s = read_onnx(path, rate_hz=100.0)
    assert [v for _, v in s["terms"]] == [0.25, 1.0, 1.0, 0.05, 1.0, 1.0] and s["history"] == [5, 1, 1, 1, 1, 1]
    notes = " ".join(s["notes"])
    assert "observation scales" not in notes and "past steps" not in notes and "control rate" not in notes
    assert "'command' is clipped" in notes and s["rate_hz"] == 100


def test_the_walking_clock_needs_its_period(tmp_path):
    path = tiny(tmp_path, obs=47, observation_names="base_ang_vel,projected_gravity,command,phase,joint_pos,joint_vel,actions")
    with pytest.raises(ValueError, match="--gait-period"):
        read_onnx(path)
    cfg = load_config(import_onnx(path, MODEL, str(tmp_path / "out"), gait_period=0.6)["obs"])
    assert cfg.gait_period_s == 0.6 and cfg.obs_dim == 47
    with pytest.raises(ValueError, match="no walking clock"):
        read_onnx(tiny(tmp_path, name="q.onnx"), gait_period=0.6)


@pytest.mark.parametrize("change,says", [
    ({"joint_names": None, "action_scale": None}, "does not carry the setup"),
    ({"observation_names": "base_ang_vel,height_scan"}, "'height_scan' is not one"),
    ({"command_names": "motion"}, "not a velocity command"),
    ({"action_scale": "0.250,0.250"}, "2 numbers for 12 joints"),
    ({"observation_terms_scale": "1.000,1.000"}, "2 entries for 6"),
    ({"observation_terms_scale": "1.000;0.500;1.000,1.000,1.000,1.000,1.000,1.000"}, "differs between joints")])
def test_what_cannot_be_built_is_refused(tmp_path, change, says):
    with pytest.raises(ValueError, match=says):
        read_onnx(tiny(tmp_path, **change))


def test_the_command_line_takes_the_onnx_alone_and_checks_it(tmp_path, capsys):
    out = str(tmp_path / "out")
    assert main(["import", tiny(tmp_path), "--model", MODEL, "--out", out]) in (0, 1)     # 1: a do-nothing policy may fall
    said = capsys.readouterr().out
    assert "note: The file does not say the control rate" in said and "With no push" in said
    assert main(["import", tiny(tmp_path), "--model", MODEL, "--out", out, "--motor-order", "a"]) == 2
    assert main(["import", tiny(tmp_path, obs=44, name="r.onnx"), "--model", MODEL, "--out", out]) == 2
    assert "Size mismatch" in capsys.readouterr().err
