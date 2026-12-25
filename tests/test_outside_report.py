# Three things the first outside tester hit: zero default angles, no replay for an early fall, "below 300%".
import pytest
import yaml

from conftest import MODEL, OBS, conditions
from fallcheck.cli import main
from fallcheck.inspect_model import ZERO_DEFAULTS
from fallcheck.stats import zero_fall_message


def test_one_run_does_not_claim_a_300_percent_bound():
    assert "300" not in zero_fall_message(1) and "too few" in zero_fall_message(1)
    assert "1.0%" in zero_fall_message(300)


def test_inspect_warns_when_every_default_is_zero(tmp_path, capsys):
    out = tmp_path / "obs.yaml"
    assert main(["inspect", "--model", MODEL, "--write", str(out)]) == 0
    assert ZERO_DEFAULTS in capsys.readouterr().out
    assert "every default angle is 0" in out.read_text()
    yaml.safe_load(out.read_text())                          # the comment must not break the file


def test_a_fall_before_the_push_still_has_frames(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    import fallcheck.replay as replay
    from fallcheck.config import load_config
    from fallcheck.sim import Env

    env = Env(MODEL, load_config(OBS))
    c = conditions(push_time=2.0)
    frames = []
    try:
        grab = replay._frame_grabber(env, {"run": 0, "fall_time": 0.4, "conditions": c.__dict__}, frames)
    except Exception as e:                                   # no OpenGL on this machine
        pytest.skip(str(e))
    env.reset(c, 0)
    for _ in range(int(0.4 / env.dt)):
        env.step([0.0] * env.cfg.n_actions)
        grab(env)
    assert frames
