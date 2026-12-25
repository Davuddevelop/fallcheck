# Weights kept beside an .onnx, included model files, the warning handler, and the compare page on a tie.
import os
import subprocess

import mujoco
import numpy as np
import onnx
from onnx import numpy_helper

from conftest import MODEL, OBS, ROOT, conditions
from fallcheck.cli import main
from fallcheck.compare import compare
from fallcheck.config import load_config
from fallcheck.gate import gate
from fallcheck.policy import external_files, file_hash, policy_hash
from fallcheck.replay import replay_case
from fallcheck.runner import check, read_runs, write_runs
from fallcheck.sim import Env, run_episode

POLICY, ZERO = os.path.join(ROOT, "examples", "policy.onnx"), "examples.policies:zero"


def split_policy(path, scale=1.0):
    """The example policy with its weights in a file beside it, as PyTorch's exporter writes them."""
    model = onnx.load(POLICY)
    for t in model.graph.initializer:
        a = numpy_helper.to_array(t)
        if a.dtype == np.float32:
            t.CopyFrom(numpy_helper.from_array(a * np.float32(scale), t.name))
    data = path.name + ".data"
    if (path.parent / data).exists():
        os.remove(path.parent / data)                    # onnx appends to an existing data file
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location=data, size_threshold=0)


def test_weights_beside_the_onnx_are_hashed_and_fetched_from_git(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "p").mkdir(parents=True)
    walk = repo / "p" / "walk.onnx"
    split_policy(walk)
    assert external_files(str(walk)) == ["walk.onnx.data"] and external_files(POLICY) == []
    assert policy_hash(POLICY) == file_hash(POLICY)
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=repo, check=True, capture_output=True)
    git("init", "-q"), git("add", "."), git("commit", "-qm", "one")
    monkeypatch.chdir(repo)
    kw = dict(baseline_ref="HEAD", runs=12, workers=1, render=False, progress=False)
    assert gate(MODEL, "p/walk.onnx", OBS, out_dir=str(tmp_path / "same"), **kw)["verdict"] == "same file"
    before, main_file = policy_hash("p/walk.onnx"), walk.read_bytes()
    split_policy(walk, scale=0.0)                        # only the weights change
    assert walk.read_bytes() == main_file and policy_hash("p/walk.onnx") != before
    r = gate(MODEL, "p/walk.onnx", OBS, out_dir=str(tmp_path / "changed"), **kw)
    assert r["verdict"] != "same file" and "falls_old" in r
    new, old = (read_runs(str(tmp_path / "changed" / v / "runs.jsonl"))[1] for v in ("new", "old"))
    assert [x["final_hash"] for x in new] != [x["final_hash"] for x in old]        # the old weights really came from git


def including_model(folder, friction="0.8"):
    """The example robot as a top file that only includes the real one, like the Menagerie scene.xml files."""
    folder.mkdir(exist_ok=True)
    with open(MODEL, encoding="utf-8") as f:
        body = f.read()
    (folder / "robot.xml").write_text(body + "\n<!-- friction " + friction + " -->\n", encoding="utf-8")
    (folder / "scene.xml").write_text('<mujoco>\n  <include file="robot.xml"/>\n</mujoco>\n', encoding="utf-8")
    return str(folder / "scene.xml")


def test_a_changed_included_file_is_noticed_and_old_records_still_compare(tmp_path, capsys):
    kw = dict(runs=3, workers=1, render=False, progress=False)
    model = including_model(tmp_path / "m")
    check(model, ZERO, OBS, out_dir=str(tmp_path / "a"), **kw)
    including_model(tmp_path / "m", friction="0.9")
    check(model, ZERO, OBS, out_dir=str(tmp_path / "b"), **kw)
    a, b = str(tmp_path / "a" / "runs.jsonl"), str(tmp_path / "b" / "runs.jsonl")
    assert any("model includes" in w for w in compare(a, b)["warnings"])
    replay_case(a, 0, policy=ZERO)
    assert "a file the model includes differs" in capsys.readouterr().out
    meta, rows = read_runs(a)
    del meta["model_includes_hash"]                      # a record from before this key
    old = str(tmp_path / "old.jsonl")
    write_runs(old, meta, rows)
    assert compare(old, b)["warnings"] == []


def test_the_warning_handler_is_only_there_while_fallcheck_steps(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert mujoco.get_mju_user_warning() is None
    cfg = load_config(os.path.join(ROOT, OBS))
    env = Env(os.path.join(ROOT, MODEL), cfg)
    r = run_episode(env, lambda o: np.zeros(cfg.n_actions), conditions(push_impulse=1e14), 0, 0)
    assert r.blew_up and mujoco.get_mju_user_warning() is None and not os.path.exists("MUJOCO_LOG.TXT")
    mine = lambda message: heard.append(message)
    heard = []
    mujoco.set_mju_user_warning(mine)
    try:
        run_episode(env, lambda o: np.zeros(cfg.n_actions), conditions(push_impulse=1e14), 0, 0)
        assert heard and mujoco.get_mju_user_warning() is not None
    finally:
        mujoco.set_mju_user_warning(None)


def test_the_compare_page_gives_the_bound_on_a_tie(tmp_path):
    check(MODEL, ZERO, OBS, out_dir=str(tmp_path / "a"), runs=20, workers=1, render=False, progress=False)
    a = str(tmp_path / "a" / "runs.jsonl")
    page = tmp_path / "page.html"
    assert main(["compare", a, a, "--html", str(page), "--no-render"]) == 0
    text = page.read_text(encoding="utf-8")
    assert "rule of three" in text and "up to about 15.0%" in text and "In 0 of them" not in text
