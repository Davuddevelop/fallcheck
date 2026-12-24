# Common mistakes: each ends with one plain line and exit code 2, never a traceback and never exit code 1
# (for `gate`, 1 means "the new policy falls more").
import json
import os
import shlex

import numpy as np
import pytest
import yaml

from conftest import MODEL, OBS, conditions
from fallcheck.cli import main
from fallcheck.compare import compare, format_comparison
from fallcheck.config import load_config
from fallcheck.importer import read_deploy
from fallcheck.policy import dry_run, load_policy
from fallcheck.runner import check, write_runs
from fallcheck.sim import Env, run_episode

POLICY, ZERO = "examples/policy.onnx", "examples.policies:zero"
BASE = open(OBS, encoding="utf-8").read()


def fails(capsys, *args) -> str:
    assert main(list(args)) == 2
    err = capsys.readouterr().err
    assert "error:" in err and "Traceback" not in err
    return err


def edited(tmp_path, change) -> str:
    doc = yaml.safe_load(BASE)
    change(doc)
    path = tmp_path / "obs.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return str(path)


def run_args(tmp_path, obs=OBS, policy=POLICY):
    return ["run", "--model", MODEL, "--policy", policy, "--obs", obs, "--runs", "2", "--workers", "1", "--no-render",
            "--out", str(tmp_path / "out")]


@pytest.mark.parametrize("change,words", [
    (lambda d: d["action"].pop("scale"), "action.scale is missing"),
    (lambda d: d["action"].pop("joints"), "action.joints is missing"),
    (lambda d: d["action"]["joints"].update({next(iter(d["action"]["joints"])): None}), "default angle of joint"),
    (lambda d: d.update(box={"push_impulse": 5}), "box.push_impulse must be [low, high]"),
    (lambda d: d.update(box={"friction": [-0.5, 1.0]}), "friction cannot be negative"),
    (lambda d: d.update(control={"rate_hz": 0}), "rate_hz must be more than 0"),
    (lambda d: d.update(push={"window_s": 0}), "window_s must be more than 0"),
    (lambda d: d.update(episode={"duration_s": 0}), "duration_s must be more than 0"),
    (lambda d: d.update(control=None), "'control' must be a section"),
])
def test_config_mistakes(tmp_path, capsys, change, words):
    assert words in fails(capsys, *run_args(tmp_path, obs=edited(tmp_path, change)))


@pytest.mark.parametrize("text,words", [("observation: [\n", "not valid YAML"), ("robot:\n\tbase_body: torso\n", "tabs"),
                                        ("- a\n- b\n", "list of settings")])
def test_broken_yaml(tmp_path, capsys, text, words):
    (tmp_path / "bad.yaml").write_text(text)
    assert words in fails(capsys, *run_args(tmp_path, obs=str(tmp_path / "bad.yaml")))


def test_bad_files_and_places(tmp_path, capsys):
    for name, content in (("junk.onnx", b"not a network"), ("empty.onnx", b"")):
        (tmp_path / name).write_bytes(content)
        path = str(tmp_path / name)
        assert "could not be loaded as an ONNX policy" in fails(capsys, *run_args(tmp_path, policy=path))
        assert "ONNX" in fails(capsys, "gate", "--model", MODEL, "--obs", OBS, "--policy", path, "--baseline", POLICY,
                               "--runs", "2", "--no-render", "--out", str(tmp_path / "g"))
    assert "is a folder" in fails(capsys, *run_args(tmp_path, obs="."))
    assert "no function called" in fails(capsys, *run_args(tmp_path, policy="examples.policies:nope"))
    (tmp_path / "out").write_text("a file")
    assert "is a file" in fails(capsys, *run_args(tmp_path))


def test_an_unforeseen_error_is_exit_2_with_the_traceback_on_request(monkeypatch, capsys):
    import fallcheck.cli as cli

    def boom(a):
        raise RuntimeError("something broke\nwith details")

    monkeypatch.setattr(cli, "_report", boom)
    err = fails(capsys, "report", "x.jsonl")
    assert "RuntimeError: something broke" in err and "with details" not in err and "FALLCHECK_DEBUG" in err
    monkeypatch.setenv("FALLCHECK_DEBUG", "1")
    assert cli.main(["report", "x.jsonl"]) == 2
    assert "Traceback" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_nan_action_stops_instead_of_counting_as_a_fall(bad):
    env = Env(MODEL, load_config(OBS))
    broken = lambda obs: np.full(env.cfg.n_actions, bad)
    with pytest.raises(ValueError, match="NaN or inf"):
        dry_run(env, broken, env.cfg, conditions(), 0)
    calls = []
    later = lambda obs: np.full(env.cfg.n_actions, bad if len(calls) > 3 or calls.append(0) else 0.0)
    with pytest.raises(ValueError, match="NaN or inf at"):
        run_episode(env, later, conditions(), 0, 0)


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    here = os.getcwd()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = tmp_path_factory.mktemp("rec")
    res = check(MODEL, POLICY, OBS, runs=3, out_dir=str(out), workers=1, render=False, progress=False)
    os.chdir(here)
    return res


def other(tmp_path, record, section, key, value) -> str:
    meta = json.loads(json.dumps(record.meta))
    meta["config"][section][key] = value
    path = str(tmp_path / "other.jsonl")
    write_runs(path, meta, record.runs)
    return path


@pytest.mark.parametrize("section,key,value", [("fall", "tilt_deg", 80.0), ("episode", "duration_s", 2.0)])
def test_compare_refuses_runs_judged_differently(tmp_path, record, section, key, value):
    with pytest.raises(ValueError, match=f"different {section} settings"):
        compare(os.path.join(record.out_dir, "runs.jsonl"), other(tmp_path, record, section, key, value))


def test_compare_warns_about_control_and_tells_same_names_apart(tmp_path, record):
    c = compare(os.path.join(record.out_dir, "runs.jsonl"), other(tmp_path, record, "control", "rate_hz", 100.0))
    assert "WARNING: the control settings differ" in format_comparison(c)
    c.update(policy_a="/x/go2_new/policy.onnx", policy_b="/x/go2_old/policy.onnx")
    assert "A: go2_new/policy.onnx\nB: go2_old/policy.onnx" in format_comparison(c)
    assert "A: new (go2_new/policy.onnx)" in format_comparison(c, ("new", "old"))


def test_no_replay_on_the_compare_page_that_does_not_match(monkeypatch, record):
    import fallcheck.replay
    from fallcheck.compare_page import _replays
    runs_b = [dict(r, fell=False) for r in record.runs]
    runs_a = [dict(r, fell=i == 0, fall_time=1.0 if i == 0 else None) for i, r in enumerate(record.runs)]
    monkeypatch.setattr(fallcheck.replay, "replay_case", lambda *a, **k: (None, False))
    page = _replays("a", "b", record.meta, record.meta, runs_a, runs_b, ("new", "old"), True)
    assert "did not reproduce" in page and "<img" not in page


def test_printed_commands_survive_spaces(tmp_path, capsys):
    out = tmp_path / "my results"
    assert main(["run", "--model", MODEL, "--policy", ZERO, "--obs", OBS, "--runs", "40", "--workers", "1", "--no-render",
                 "--out", str(out)]) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("Replay a fall:"))
    words = shlex.split(line.split(":", 1)[1], posix=os.name != "nt")
    assert os.path.exists(words[2].strip('"'))


DEPLOY = {"joint_ids_map": list(range(12)), "stiffness": [25.0] * 12, "damping": [0.5] * 12, "default_joint_pos": [0.0] * 12,
          "step_dt": 0.02, "actions": {"JointPositionAction": {"scale": [0.25] * 12}},
          "observations": {"projected_gravity": {"scale": [1.0] * 3}}}


@pytest.mark.parametrize("change,words", [
    (lambda d: d["actions"]["JointPositionAction"].pop("scale"), "has no scale"),
    (lambda d: d.update(actions=None), "actions is empty"),
    (lambda d: d.update(observations=None), "observations is empty"),
    (lambda d: d.update(stiffness=[25.0] * 3), "stiffness has 3 numbers"),
    (lambda d: d.update(stiffness=25.0), "stiffness must be a list"),
    (lambda d: d.update(step_dt=0), "step_dt"),
    (lambda d: d.update(default_joint_pos=[0.0] * 5), "default_joint_pos has 5 numbers"),
    (lambda d: d["observations"].update(projected_gravity=None), "missing or has the wrong form"),
])
def test_deploy_mistakes(tmp_path, change, words):
    doc = json.loads(json.dumps(DEPLOY))
    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump(doc))
    assert read_deploy(str(path))["rate_hz"] == 50.0
    change(doc)
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match=words):
        read_deploy(str(path))


def test_broken_deploy_yaml(tmp_path, capsys):
    (tmp_path / "deploy.yaml").write_text("actions: [\n")
    assert "not valid YAML" in fails(capsys, "import", str(tmp_path / "deploy.yaml"), "--model", MODEL)


def test_why_says_when_the_policy_starts_returning_nan():
    from fallcheck.why import describe, trial
    cfg = load_config(OBS)
    calls = []
    later = lambda obs: np.full(cfg.n_actions, np.nan if len(calls) > 10 or calls.append(0) else 0.0)
    r = trial(yaml.safe_load(BASE), MODEL, later)
    assert not r["walks"] and r["nan_at"] > 0
    assert "returns NaN or inf" in describe({"as_is": r, "tried": 0, "kinds": {}, "fixes": [], "memory": None})


def test_replay_says_when_the_joint_order_changed(tmp_path, capsys):
    from fallcheck.replay import replay_case
    obs = tmp_path / "obs.yaml"
    obs.write_text(BASE)
    res = check(MODEL, POLICY, str(obs), runs=1, out_dir=str(tmp_path / "out"), workers=1, render=False, progress=False)
    runs = str(tmp_path / "out" / "runs.jsonl")
    assert replay_case(runs, 0)[1] and "joint order" not in capsys.readouterr().out
    doc = yaml.safe_load(BASE)
    doc["action"]["joints"] = dict(reversed(list(doc["action"]["joints"].items())))
    obs.write_text(yaml.safe_dump(doc, sort_keys=False))
    assert load_config(str(obs)).hash == res.meta["config_hash"]          # the fingerprint cannot see it
    replay_case(runs, 0)
    assert "joint order differs: action.joints" in capsys.readouterr().out


def test_a_blown_up_simulation_never_counts_as_up(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)                                    # MuJoCo writes MUJOCO_LOG.TXT where it stands
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model, obs = os.path.join(root, MODEL), os.path.join(root, OBS)
    env = Env(model, load_config(obs))
    still = lambda o: np.zeros(env.cfg.n_actions)
    r = run_episode(env, still, conditions(push_impulse=1e14), 0, 0)
    assert r.blew_up and r.fell and r.fall_time is not None
    assert not run_episode(env, still, conditions(), 0, 0).blew_up       # the next run starts clean

    doc = yaml.safe_load(BASE)
    doc["box"] = {**(doc.get("box") or {}), "push_impulse": [1e14, 2e14]}
    (tmp_path / "wild.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    monkeypatch.syspath_prepend(root)
    assert main(["run", "--model", model, "--policy", "examples.policies:zero", "--obs", "wild.yaml", "--runs", "3",
                 "--workers", "1", "--no-render", "--out", "out"]) == 0
    assert "3 runs blew up the simulator" in capsys.readouterr().out
    assert "3 runs blew up the simulator" in (tmp_path / "out" / "report.md").read_text()

    from fallcheck.gate import summary
    told = summary({"verdict": "nothing to compare", "runs": 3, "falls_new": 3, "blew_new": 2})
    assert "blew up" in told and "2 of the new policy's runs" in told


def test_runs_files_without_the_blow_up_mark_still_load(tmp_path, record):
    from fallcheck.report import regenerate
    old = [{k: v for k, v in r.items() if k != "blew_up"} for r in record.runs]
    path = str(tmp_path / "runs.jsonl")
    write_runs(path, record.meta, old)
    regenerate(path)
    assert compare(path, path)["warnings"] == []


@pytest.mark.parametrize("tag", ["motor", "velocity"])
def test_a_model_with_torque_motors_is_refused(tmp_path, capsys, tag):
    import re
    xml = open(MODEL, encoding="utf-8").read()
    xml = re.sub(r'<position name="(\w+)" joint="(\w+)" ctrlrange="[^"]*"/>', rf'<{tag} name="\1" joint="\2"/>', xml)
    xml = re.sub(r"<default>\s*<position [^>]*/>", "<default>", xml) if "<default>" in xml else xml
    xml = re.sub(r'\n\s*<position kp="8"[^>]*/>', "", xml)
    (tmp_path / "torque.xml").write_text(xml)
    args = run_args(tmp_path)
    args[args.index("--model") + 1] = str(tmp_path / "torque.xml")
    assert "position actuators" in fails(capsys, *args)
