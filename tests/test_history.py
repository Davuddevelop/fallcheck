# A policy that sees the last few steps of each term: the layout, the fingerprint, replay, import and `why`.
import mujoco
import numpy as np
import pytest
import yaml

import fallcheck.why as why
from conftest import MODEL, OBS, ROOT, conditions
from fallcheck.config import load_config
from fallcheck.importer import UNITREE_G1_29, import_deploy, read_deploy
from fallcheck.memory import unlike_training
from fallcheck.policy import check_policy_sizes, load_policy
from fallcheck.runner import check
from fallcheck.replay import replay_case
from fallcheck.sim import Env
from test_import import deploy

# the example robot's terms: angular velocity, gravity, joint angles, joint speeds, last action
SIZES = [3, 3, 12, 12, 12]


def layout(tmp_path, history=None, per_term=(), name="obs.yaml"):
    doc = yaml.safe_load(open(OBS))
    if history is not None:
        doc["history"] = history
    for i, n in per_term:
        doc["observation"][i]["history"] = n
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return str(path)


def frames(env, steps):
    """What one step looks like, per term, for a few steps of a moving robot, then the same states seen with history."""
    env.reset(conditions(), 0)
    out = [env._frame()]
    for k in range(steps):
        env.step(np.full(12, 0.1 * (k + 1)))
        out.append(env._frame())
    return out


def run_to(env, steps):
    obs = env.reset(conditions(), 0)
    for k in range(steps):
        obs = env.step(np.full(12, 0.1 * (k + 1)))
    return obs


def expected(past, history, newest_first=False, by_frame=False):
    """Written out the slow way: `past` holds one frame per step, the first one repeated before the start."""
    mine = []
    for i, h in enumerate(history):
        padded = [past[0]] * h + past[1:]
        steps = [f[i] for f in padded[-h:]]
        mine.append(steps[::-1] if newest_first else steps)
    parts = [p for frame in zip(*mine) for p in frame] if by_frame else [p for term in mine for p in term]
    return np.concatenate(parts).astype(np.float32)


@pytest.mark.parametrize("newest_first,by_frame", [(False, False), (True, False), (False, True), (True, True)])
def test_every_layout_is_built_from_the_last_steps(tmp_path, newest_first, by_frame):
    plain = frames(Env(MODEL, load_config(OBS)), 6)
    cfg = load_config(layout(tmp_path, {"steps": 3, "newest_first": newest_first, "by_frame": by_frame}))
    env = Env(MODEL, cfg)
    for steps in (0, 1, 6):                       # at the start, while the history fills, and once it is full
        obs = run_to(env, steps)
        assert np.array_equal(obs, expected(plain[:steps + 1], [3] * 5, newest_first, by_frame))
        assert obs.size == cfg.obs_dim == 3 * sum(SIZES)
    assert np.array_equal(env.observe(), obs)     # reading does not move the history on


def test_history_per_term(tmp_path):
    plain = frames(Env(MODEL, load_config(OBS)), 5)
    cfg = load_config(layout(tmp_path, per_term=[(0, 4), (3, 2)]))
    obs = run_to(Env(MODEL, cfg), 5)
    assert np.array_equal(obs, expected(plain, [4, 1, 1, 2, 1]))
    assert cfg.obs_dim == 4 * 3 + 3 + 12 + 2 * 12 + 12 and "base_ang_vel(3 x 4 steps) + projected_gravity(3)" in cfg.describe_obs()
    assert [len(c) for c in cfg.term_columns()] == [12, 3, 12, 24, 12]
    assert sorted(i for c in cfg.term_columns() for i in c) == list(range(cfg.obs_dim))


def test_fingerprint_is_unchanged_without_history_and_the_same_however_it_is_written(tmp_path):
    base = load_config(OBS)
    assert base.hash == "b036ef04e30e"                                  # fixed, so older runs files still match
    one = load_config(layout(tmp_path, {"steps": 1, "newest_first": True}))
    assert one.hash == base.hash and one.describe_obs() == base.describe_obs()
    every = load_config(layout(tmp_path, {"steps": 5}))
    each = load_config(layout(tmp_path, per_term=[(i, 5) for i in range(5)]))
    newest = load_config(layout(tmp_path, {"steps": 5, "newest_first": True}))
    assert every.hash == each.hash and len({every.hash, newest.hash, base.hash}) == 3


@pytest.mark.parametrize("history,per_term,says", [
    (5, (), "history: {steps: 5}"), ({"steps": 0}, (), "from 1 to 100"), ({"step": 5}, (), "Unknown setting"),
    ({"newest_first": "yes"}, (), "true or false"), (None, [(0, 2.5)], "whole number"),
    ({"by_frame": True}, [(0, 5)], "same number of steps")])
def test_wrong_history_is_refused(tmp_path, history, per_term, says):
    with pytest.raises(ValueError, match=says.replace("{", r"\{").replace("}", r"\}")):
        load_config(layout(tmp_path, history, per_term))


def test_a_policy_wanting_more_inputs_gets_a_hint():
    class Policy:
        in_dim, out_dim = 210, 12
    with pytest.raises(ValueError, match="history: {steps: 5}".replace("{", r"\{")):
        check_policy_sizes(Policy(), load_config(OBS))


def test_memory_check_reads_each_term_where_it_is(tmp_path):
    cfg = load_config(layout(tmp_path, {"steps": 3, "by_frame": True}))
    env = Env(MODEL, cfg)
    mean = env.reset(conditions(), 0).astype(float)
    at = cfg.term_columns()[1]                    # training saw gravity pointing the other way
    mean[at] *= -1
    found = unlike_training(env, cfg, lambda obs: np.zeros(12), conditions(), (mean, np.full(mean.size, 0.2)))
    assert [f["term"] for f in found] == ["projected_gravity"] and found[0]["at"] in at


def test_replay_is_bit_for_bit_with_history(tmp_path, monkeypatch):
    (tmp_path / "steady.py").write_text("import numpy as np\ndef policy(obs):\n    return 0.3 * np.tanh(obs[-12:] + obs[:12])\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    obs = layout(tmp_path, {"steps": 4})
    runs = check(MODEL, "steady:policy", obs, runs=3, out_dir=str(tmp_path / "out"), workers=1, render=False, progress=False)
    for r in runs.runs:
        _, same = replay_case(str(tmp_path / "out" / "runs.jsonl"), r["run"], policy="steady:policy")
        assert same


def test_why_finds_history_in_the_wrong_order(tmp_path, monkeypatch):
    changed = [c for c in why._changes(yaml.safe_load(open(layout(tmp_path, {"steps": 5}))), mujoco.MjModel.from_xml_path(MODEL))
               if c[0] == "history layout"]
    assert [c[1].split(",")[0] for c in changed] == ["history: newest_first true", "history: by_frame true"]
    assert not [c for c in why._changes(yaml.safe_load(open(OBS)), mujoco.MjModel.from_xml_path(MODEL)) if c[0] == "history layout"]
    # the example policy behind a reader that expects term by term; fed anything else it throws its legs about
    inner = load_policy(f"{ROOT}/examples/policy.onnx")
    cfg = load_config(layout(tmp_path, {"steps": 5}))
    newest = [i for c, n in zip(cfg.term_columns(), SIZES) for i in c[-n:]]
    up = cfg.term_columns()[1][-1]                # gravity along the body's up axis: close to -1 while standing

    def reader(obs):
        return inner(obs[newest]) if obs[up] < -0.5 else np.tile([1.0, -3.0, 3.0], 4)
    monkeypatch.setattr(why, "load_policy", lambda path: reader)
    monkeypatch.setattr(why, "SECONDS", 3.0)
    monkeypatch.setattr(why, "SEEDS", 1)
    wrong = layout(tmp_path, {"steps": 5, "by_frame": True}, name="wrong.yaml")
    r = why.find_why(MODEL, "unused", wrong)
    assert not r["as_is"]["walks"] and any("by_frame false" in f["change"] for f in r["fixes"])


def test_import_reads_history_and_the_g1_motor_order(tmp_path):
    s = read_deploy(deploy(tmp_path, history=5))
    assert s["history"] == [5, 1, 1, 1, 1, 1] and not s["by_frame"]
    cfg = load_config(import_deploy(deploy(tmp_path, history=5), MODEL, str(tmp_path / "out"))["obs"])
    assert cfg.history == [5, 1, 1, 1, 1, 1] and cfg.obs_dim == 45 + 4 * 3
    with pytest.raises(ValueError, match="different history_length"):
        read_deploy(deploy(tmp_path, history=5, extra="  use_gym_history: true\n"))
    ids = list(range(29))[::-1]
    doc = {"joint_ids_map": ids, "step_dt": 0.02, "stiffness": list(range(29)), "damping": [1.0] * 29,
           "default_joint_pos": [0.0] * 29, "actions": {"JointPositionAction": {"scale": [0.25] * 29}},
           "observations": {"use_gym_history": True, "projected_gravity": {"history_length": 3}, "last_action": {"history_length": 3}}}
    path = tmp_path / "g1.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    g1 = read_deploy(str(path))
    assert g1["by_frame"] and g1["joints"] == UNITREE_G1_29[::-1] and g1["kp"]["left_hip_pitch_joint"] == 0
    assert g1["kp"]["right_wrist_yaw_joint"] == 28 and any("G1" in n for n in g1["notes"])


def test_import_puts_a_joint_torque_limit_on_the_motor(tmp_path):
    xml = open(MODEL).read()
    name = "FL_hip_joint"
    assert f'name="{name}"' in xml
    model = tmp_path / "limited.xml"
    model.write_text(xml.replace(f'name="{name}"', f'name="{name}" actuatorfrcrange="-4 4"'))
    r = import_deploy(deploy(tmp_path), str(model), str(tmp_path / "out"))
    a = mujoco.MjModel.from_xml_path(r["model"]).actuator(name)
    assert a.forcelimited[0] and list(a.forcerange) == [-4, 4]
