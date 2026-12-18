# Mistakes in the observation layout must fail early, with a clear message.
import pytest

from conftest import MODEL, OBS
from fallcheck.config import load_config
from fallcheck.policy import check_policy_sizes


class FakePolicy:
    def __init__(self, in_dim, out_dim):
        self.in_dim, self.out_dim = in_dim, out_dim


def test_obs_size_mismatch_is_explained():
    cfg = load_config(OBS)
    assert cfg.obs_dim == 42
    with pytest.raises(ValueError) as e:
        check_policy_sizes(FakePolicy(45, 12), cfg)
    msg = str(e.value)
    assert "45" in msg and "42" in msg and "joint_pos(12)" in msg


def test_action_size_mismatch_is_explained():
    with pytest.raises(ValueError, match="outputs 8 values"):
        check_policy_sizes(FakePolicy(42, 8), load_config(OBS))


def test_matching_sizes_pass():
    check_policy_sizes(FakePolicy(42, 12), load_config(OBS))


def test_unknown_yaml_key_is_an_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(open(OBS).read().replace("episode:", "epizode:"))
    with pytest.raises(ValueError, match="epizode"):
        load_config(str(bad))


def test_unknown_observation_term_is_an_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(open(OBS).read().replace("base_ang_vel", "base_ang_velocity"))
    with pytest.raises(ValueError, match="unknown observation term"):
        load_config(str(bad))


def test_wrong_joint_name_is_an_error(tmp_path):
    import fallcheck.sim as sim
    bad = tmp_path / "bad.yaml"
    bad.write_text(open(OBS).read().replace("FL_hip_joint", "FL_hipp_joint"))
    with pytest.raises(ValueError, match="FL_hipp_joint"):
        sim.Env(MODEL, load_config(str(bad)))


def test_policy_returning_wrong_shape_is_reported(tmp_path, monkeypatch):
    from fallcheck import check
    (tmp_path / "badpol.py").write_text("import numpy as np\ndef p(obs):\n    return np.zeros(5)\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="expected \\(12,\\)"):
        check(MODEL, "badpol:p", OBS, runs=2, out_dir=None, workers=1, progress=False)
