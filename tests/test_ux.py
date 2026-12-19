# The first-five-minutes behaviour a stranger depends on: clear errors, a readable report, and the command input.
import os

import numpy as np
import pytest

from conftest import MODEL, OBS, ROOT
from fallcheck import check
from fallcheck.cli import main
from fallcheck.config import load_config
from fallcheck.report import findings, lead_sentences
from fallcheck.sim import Env


def test_runs_zero_and_missing_model_give_clear_errors(capsys):
    assert main(["run", "--model", MODEL, "--policy", "examples/policy.onnx", "--obs", OBS, "--runs", "0"]) == 2
    assert "at least 1" in capsys.readouterr().err
    assert main(["run", "--model", "nope.xml", "--policy", "examples/policy.onnx", "--obs", OBS, "--runs", "3"]) == 2
    assert "Model file not found: nope.xml" in capsys.readouterr().err


def _summary(n, falls, bins):
    return {"n": n, "falls": falls, "breakdown": {"push_impulse": bins, "push_yaw_deg": [], "push_time": [],
            "slope_deg": [], "payload_kg": [], "friction": [], "motor_weakness_pct": []}}


def test_a_clearly_worse_range_is_reported_and_a_flat_one_is_not():
    clear = _summary(300, 12, [(0, 1, 75, 0), (1, 2, 75, 0), (2, 3, 75, 1), (3, 4, 75, 11)])
    f = findings(clear)
    assert len(f) == 1 and f[0]["falls"] == 11 and f[0]["name"] == "push_impulse"
    assert "requested push impulse 3 to 4" in lead_sentences(clear)[0]
    flat = _summary(300, 12, [(0, 1, 75, 3), (1, 2, 75, 3), (2, 3, 75, 3), (3, 4, 75, 3)])
    assert findings(flat) == []
    assert "No single condition stands out" in lead_sentences(flat)[0]


def test_no_falls_says_so_with_the_rule_of_three():
    text = lead_sentences(_summary(300, 0, [(0, 1, 300, 0)]))[0]
    assert "No run fell" in text and "1.0%" in text


def test_report_html_leads_with_the_plain_answer(tmp_path):
    check(MODEL, "examples.policies:zero", OBS, runs=6, out_dir=str(tmp_path), workers=1, progress=False, render=False)
    page = (tmp_path / "report.html").read_text()
    assert "of 6</span> runs fell" in page and "What stands out" in page and 'class="dots"' in page
    assert "test box listed in this report" in page and "<details>" in page


def test_command_term_is_added_to_the_observation_and_sized(tmp_path):
    lines = open(OBS).read().split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith("  - {term: last_action"))
    lines.insert(i + 1, "  - {term: command, value: [0.5, 0.0, 0.0], scale: 2.0}")
    text = "\n".join(lines)
    assert "command" in text
    path = tmp_path / "obs.yaml"
    path.write_text(text)
    cfg = load_config(str(path))
    assert cfg.obs_dim == 45 and "command(3)" in cfg.describe_obs()
    from conftest import conditions
    env = Env(MODEL, cfg)
    obs = env.reset(conditions(), 0)
    assert obs.shape == (45,) and np.allclose(obs[-3:], [1.0, 0.0, 0.0])      # value * scale


def test_command_term_mistakes_are_explained(tmp_path):
    base = open(OBS).read()
    for bad, msg in [("  - {term: command, scale: 1.0}", "needs a list of numbers"),
                     ("  - {term: command, value: [], scale: 1.0}", "needs a list of numbers"),
                     ("  - {term: joint_pos, value: [1], scale: 1.0}", "unknown keys")]:
        path = tmp_path / "bad.yaml"
        path.write_text(base.replace("observation:\n", "observation:\n" + bad + "\n", 1))
        with pytest.raises(ValueError, match=msg):
            load_config(str(path))


def test_base_lin_vel_is_the_body_frame_velocity_and_validates_its_site(tmp_path):
    from conftest import conditions
    lines = open(OBS).read().split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith("observation:"))
    lines.insert(i + 1, "  - {term: base_lin_vel, scale: 1.0}")
    path = tmp_path / "obs.yaml"
    path.write_text("\n".join(lines))
    cfg = load_config(str(path))
    assert cfg.obs_dim == 45 and cfg.describe_obs().startswith("base_lin_vel(3)")
    env = Env(MODEL, cfg)
    env.reset(conditions(), 0)
    env.data.qvel[env.base_dof:env.base_dof + 3] = [1.0, 0.0, 0.0]     # moving 1 m/s along world x
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    R = env.data.xmat[env.base].reshape(3, 3)
    assert np.allclose(env.observe()[:3], R.T @ np.array([1.0, 0.0, 0.0]), atol=1e-6)
    bad = tmp_path / "bad.yaml"
    bad.write_text("\n".join(lines).replace("{term: base_lin_vel, scale: 1.0}", "{term: base_lin_vel, site: nope}"))
    with pytest.raises(ValueError, match="no site called 'nope'"):
        Env(MODEL, load_config(str(bad)))
