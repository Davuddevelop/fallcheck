# A fixed delay on the sensor readings and on the actions, in whole control steps.
import os
import mujoco
import numpy as np
import pytest
import yaml

import fallcheck.why as why
from conftest import MODEL, OBS, ROOT, conditions
from fallcheck.compare import compare
from fallcheck.config import load_config
from fallcheck.replay import replay_case
from fallcheck.runner import check
from fallcheck.sim import Env

# the example's terms and their sizes: angular velocity, gravity, joint angles, joint speeds (sensed), last action (not)
SIZES, SENSED = [3, 3, 12, 12, 12], 4


def layout(tmp_path, delay=None, history=None, name="obs.yaml"):
    doc = yaml.safe_load(open(OBS))
    if delay is not None:
        doc["delay"] = delay
    if history:
        doc["history"] = {"steps": history}
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return str(path)


def drive(env, steps):
    """The observations of a robot moved the same way every time."""
    seen = [env.reset(conditions(), 0)]
    for k in range(steps):
        seen.append(env.step(np.full(12, 0.1 * (k + 1))))
    return seen


def late_copy(true, d):
    """Written out the slow way: sensor terms from `d` steps back, the last action current."""
    cut = sum(SIZES[:SENSED])
    return [np.concatenate([true[max(k - d, 0)][:cut], true[k][cut:]]) for k in range(len(true))]


def test_sensor_readings_arrive_late_and_the_last_action_does_not(tmp_path):
    true = drive(Env(MODEL, load_config(OBS)), 6)
    for d in (1, 3):
        env = Env(MODEL, load_config(layout(tmp_path, {"observation_steps": d})))
        got = drive(env, 6)
        assert all(np.array_equal(a, b) for a, b in zip(got, late_copy(true, d)))
        assert np.array_equal(env.observe(), got[-1])                     # reading does not move the delay on
        assert env.state_hash() == drive_hash(OBS, 6)                     # same actions, so the robot moved the same


def drive_hash(obs, steps):
    env = Env(MODEL, load_config(obs))
    drive(env, steps)
    return env.state_hash()


def test_history_holds_what_the_policy_saw(tmp_path):
    true = drive(Env(MODEL, load_config(OBS)), 6)
    cfg = load_config(layout(tmp_path, {"observation_steps": 2}, history=3))
    got = drive(Env(MODEL, cfg), 6)
    seen = late_copy(true, 2)
    for k, obs in enumerate(got):
        for i, columns in enumerate(cfg.term_columns()):
            at = sum(SIZES[:i])
            want = np.concatenate([seen[max(j, 0)][at:at + SIZES[i]] for j in (k - 2, k - 1, k)])
            assert np.array_equal(obs[columns], want), (k, i)


def test_motors_follow_the_action_late(tmp_path):
    env = Env(MODEL, load_config(layout(tmp_path, {"action_steps": 2})))
    env.reset(conditions(), 0)
    applied = []
    for k in range(5):
        obs = env.step(np.full(12, k + 1.0))
        applied.append((env.data.ctrl[env.act] - env.default)[0] / env.cfg.action_scale)
        assert obs[-1] == k + 1.0                                          # last_action is what the policy just said
    assert applied == pytest.approx([0, 0, 1, 2, 3])
    env.reset(conditions(), 0)                                             # nothing is left over from the last episode
    env.step(np.ones(12))
    assert np.allclose(env.data.ctrl[env.act], env.default)


def test_no_delay_changes_nothing_and_a_delay_is_fingerprinted(tmp_path):
    base = load_config(OBS)
    zero = load_config(layout(tmp_path, {"observation_steps": 0, "action_steps": 0}))
    assert base.hash == zero.hash == "b036ef04e30e" and zero.resolved == base.resolved
    one, other = (load_config(layout(tmp_path, {k: 1})) for k in ("observation_steps", "action_steps"))
    assert len({base.hash, one.hash, other.hash}) == 3 and one.obs_dim == base.obs_dim
    assert drive_hash(layout(tmp_path, {"action_steps": 1}), 6) != drive_hash(OBS, 6)


@pytest.mark.parametrize("delay,says", [(1, "is written as"), ({"observation_steps": -1}, "from 0 to 100"),
                                        ({"action_steps": 1.5}, "whole number"), ({"steps": 1}, "Unknown setting")])
def test_a_wrong_delay_is_refused(tmp_path, delay, says):
    with pytest.raises(ValueError, match=says):
        load_config(layout(tmp_path, delay))


def test_delayed_runs_replay_bit_for_bit_and_compare_says_so(tmp_path):
    policy = os.path.join(ROOT, "examples", "policy.onnx")
    late = layout(tmp_path, {"observation_steps": 1, "action_steps": 1}, history=1)
    for obs, out in ((OBS, "now"), (late, "late")):
        res = check(MODEL, policy, obs, runs=3, out_dir=str(tmp_path / out), workers=1, render=False, progress=False)
    for r in res.runs:
        assert replay_case(str(tmp_path / "late" / "runs.jsonl"), r["run"])[1]
    assert "actions 20 ms late (1 control step)" in (tmp_path / "late" / "report.md").read_text()
    told = compare(str(tmp_path / "now" / "runs.jsonl"), str(tmp_path / "late" / "runs.jsonl"))["warnings"]
    assert any("delay settings differ" in w for w in told)


def test_why_tries_one_step_late_and_removing_a_delay(tmp_path):
    model = mujoco.MjModel.from_xml_path(MODEL)
    for delay, words in ((None, ["delay.observation_steps 0 -> 1", "delay.action_steps 0 -> 1"]),
                         ({"action_steps": 3}, ["delay.observation_steps 0 -> 1", "delay.action_steps 3 -> 0"])):
        doc = yaml.safe_load(open(layout(tmp_path, delay)))
        found = [c for c in why._changes(doc, model) if c[0] == "delay"]
        assert [c[1].split(":")[0] for c in found] == words
        d = yaml.safe_load(open(layout(tmp_path, delay)))
        found[1][2](d)
        assert d["delay"] == {"action_steps": 0 if delay else 1}
