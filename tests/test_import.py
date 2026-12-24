# Importing a deploy.yaml: joint order, gains and refusals.
import mujoco
import pytest
import yaml

from conftest import MODEL, ROOT
from fallcheck.config import load_config
from fallcheck.importer import UNITREE_QUAD, import_deploy, read_deploy

# a policy that orders joints by type (all hips, then thighs, then calves), as PhysX-trained ones do
IDS = [3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8]


def deploy(tmp_path, history=1, joint_scale=None, extra=""):
    doc = {
        "joint_ids_map": IDS, "step_dt": 0.02,
        "stiffness": [20.0, 30.0, 40.0] * 4, "damping": [1.0, 1.5, 2.0] * 4,      # motor order: hip, thigh, calf
        "default_joint_pos": [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
        "actions": {"JointPositionAction": {"scale": [0.25] * 12, "offset": None, "clip": None}},
        "observations": {
            "base_ang_vel": {"scale": [0.2] * 3, "history_length": history},
            "projected_gravity": {"scale": [1.0] * 3},
            "velocity_commands": {"scale": [1.0] * 3},
            "joint_pos_rel": {"scale": joint_scale or [1.0] * 12},
            "joint_vel_rel": {"scale": [0.05] * 12},
            "last_action": {"scale": [1.0] * 12}},
    }
    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False) + extra)
    return str(path)


def test_joint_order_and_gains_follow_the_motor_map(tmp_path):
    s = read_deploy(deploy(tmp_path))
    assert s["joints"][:5] == ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint", "FL_thigh_joint"]
    assert all(s["kp"][j] == {"hip": 20, "thigh": 30, "calf": 40}[j.split("_")[1]] for j in UNITREE_QUAD)


def test_the_written_model_and_layout_load(tmp_path):
    r = import_deploy(deploy(tmp_path), MODEL, str(tmp_path / "out"))
    cfg = load_config(r["obs"])
    assert cfg.obs_dim == 45 and cfg.n_actions == 12 and cfg.joint_names[0] == "FL_hip_joint"
    m = mujoco.MjModel.from_xml_path(r["model"])
    a = m.actuator("FL_calf_joint")
    assert a.gainprm[0] == 40 and a.biasprm[2] == -2 and m.opt.timestep == 0.005


def test_training_tags_are_ignored_and_the_unsupported_is_refused(tmp_path):
    assert read_deploy(deploy(tmp_path, extra="junk: !!python/object/apply:builtins.slice [null, null, null]\n"))
    with pytest.raises(ValueError, match="history_length 500"):
        read_deploy(deploy(tmp_path, history=500))
    with pytest.raises(ValueError, match="differs between joints"):
        read_deploy(deploy(tmp_path, joint_scale=[1.0] * 6 + [0.5] * 6))
