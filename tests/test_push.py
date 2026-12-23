# Requested vs delivered impulse: the push is applied in whole 20 ms control steps (50 Hz).
import numpy as np
import pytest

from conftest import MODEL, OBS, conditions
from fallcheck.config import load_config
from fallcheck.sim import Env


def delivered(push_time, requested=3.0):
    env = Env(MODEL, load_config(OBS))
    env.reset(conditions(push_impulse=requested, push_time=push_time), sim_seed=0)
    for _ in range(env.n_steps):
        env.step(np.zeros(12))
    return env.delivered


def test_control_step_is_20ms():
    env = Env(MODEL, load_config(OBS))
    assert env.dt == pytest.approx(0.02) and env.substeps == 10


def test_push_covering_three_steps_delivers_120_percent():
    # window [0.495, 0.545) contains the step starts 0.50, 0.52, 0.54 -> 3 steps * 0.02 s * (3 N*s / 0.05 s)
    assert delivered(0.495) == pytest.approx(3.0 * 1.2)


def test_push_covering_two_steps_delivers_80_percent():
    # window [0.505, 0.555) contains the step starts 0.52, 0.54 -> 2 steps
    assert delivered(0.505) == pytest.approx(3.0 * 0.8)


def test_zero_push_delivers_nothing():
    assert delivered(1.0, requested=0.0) == 0.0


def test_delivered_is_never_outside_80_to_120_percent_with_default_window():
    for t in np.linspace(0.5, 1.5, 23):
        assert 0.8 - 1e-9 <= delivered(float(t)) / 3.0 <= 1.2 + 1e-9


def test_a_window_that_splits_a_control_step_is_pointed_out(tmp_path, capsys):
    import yaml
    from conftest import OBS
    from fallcheck.cli import _push_note
    _push_note(OBS)                                              # the default, 0.05 s at 50 Hz: two and a half steps
    assert "window_s: 0.04" in capsys.readouterr().err
    doc = yaml.safe_load(open(OBS))
    doc["push"] = {"window_s": 0.04}
    path = tmp_path / "obs.yaml"
    path.write_text(yaml.safe_dump(doc))
    _push_note(str(path))
    assert capsys.readouterr().err == ""
