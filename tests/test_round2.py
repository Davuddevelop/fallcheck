# Blown-up simulations, ties with nothing to separate them, and bad input to chain, why and import.
import os

import numpy as np
import onnx
import pytest
import yaml
from onnx import TensorProto, helper

from conftest import MODEL, OBS, ROOT
from fallcheck.cli import main
from fallcheck.compare import compare, format_comparison
from fallcheck.config import load_config
from fallcheck.effects import condition_effects
from fallcheck.gate import gate, summary
from fallcheck.sim import Env

POLICY, ZERO = os.path.join("examples", "policy.onnx"), "examples.policies:zero"


def wild(tmp_path) -> str:
    """A box whose every push blows the simulation up."""
    with open(OBS, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    doc["box"] = {**(doc.get("box") or {}), "push_impulse": [1e14, 2e14]}
    path = tmp_path / "wild.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("workers", [1, 2])
def test_a_gate_where_everything_blows_up_is_an_error_and_quiet(tmp_path, workers, capfd):
    before = os.path.exists("MUJOCO_LOG.TXT")
    code = main(["gate", "--model", MODEL, "--obs", wild(tmp_path), "--policy", ZERO, "--baseline", POLICY, "--runs", "4",
                 "--workers", str(workers), "--no-render", "--out", str(tmp_path / "g")])
    said = capfd.readouterr()
    assert code == 2 and "could not check" in said.out and "4 of the new policy's runs" in said.out
    assert "Nan, Inf or huge" not in said.out + said.err and "NO EFFECT" not in said.err
    assert os.path.exists("MUJOCO_LOG.TXT") == before


def test_a_blown_new_file_and_an_unchanged_one_are_errors_too(tmp_path):
    kw = dict(runs=3, workers=1, render=False, progress=False)
    r = gate(MODEL, POLICY, wild(tmp_path), baseline=POLICY, out_dir=str(tmp_path / "g"), **kw)
    assert r["verdict"] == "error" and "no verdict" in summary(r)


def test_the_probe_says_nothing_when_it_blew_up():
    cfg = load_config(OBS)
    cfg.box["push_impulse"] = (1e14, 2e14)
    found = condition_effects(Env(MODEL, cfg), lambda o: np.zeros(cfg.n_actions), cfg)
    assert False not in found.values()


def test_no_run_separating_the_two_is_not_reported_as_exactly_equal(tmp_path):
    r = gate(MODEL, ZERO, OBS, baseline="examples.policies:zero", runs=20, out_dir=str(tmp_path / "g"), workers=1,
             render=False, progress=False)
    text = summary(r)
    assert "did only one of the two fall" in text and "up to about 15.0%" in text and "0.0 points" not in text
    c = compare(os.path.join(str(tmp_path / "g"), "new", "runs.jsonl"), os.path.join(str(tmp_path / "g"), "old", "runs.jsonl"))
    said = format_comparison(c)
    assert "rule of three" in said and "+0.0 to +0.0" not in said


def _net(path, weight, meta=None) -> str:
    n, m = weight.shape
    graph = helper.make_graph(
        [helper.make_node("Sub", ["x", "mean"], ["c"]), helper.make_node("Div", ["c", "std"], ["z"]), helper.make_node("MatMul", ["z", "w"], ["y"])],
        "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, n])], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, m])],
        [helper.make_tensor("mean", TensorProto.FLOAT, [n], [0.0] * n), helper.make_tensor("std", TensorProto.FLOAT, [n], [1.0] * n),
         helper.make_tensor("w", TensorProto.FLOAT, [n, m], weight.ravel().tolist())])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    for k, v in (meta or {}).items():
        model.metadata_props.add(key=k, value=v)
    onnx.save(model, str(path))
    return str(path)


def test_chain_refuses_a_first_network_that_gives_nan(tmp_path, capsys):
    bad = _net(tmp_path / "bad.onnx", np.full((4, 4), np.nan))
    second = _net(tmp_path / "second.onnx", np.zeros((4, 2)))
    assert main(["chain", bad, second, "--at", "0"]) == 2
    said = capsys.readouterr()
    assert "NaN or inf" in said.err and "nan" not in said.out


@pytest.mark.parametrize("text", ["observation: [\n", "observation:\n  - {term: nope}\naction: {scale: 1, joints: {a: 0}}\n"])
def test_why_names_the_users_file(tmp_path, capsys, text):
    path = tmp_path / "mine.yaml"
    path.write_text(text, encoding="utf-8")
    assert main(["why", "--model", MODEL, "--policy", POLICY, "--obs", str(path)]) == 2
    assert str(path) in capsys.readouterr().err


META = {"joint_names": "a,b", "joint_stiffness": "1,1", "joint_damping": "1,1", "default_joint_pos": "0,0",
        "observation_names": "joint_pos", "action_scale": "1"}


@pytest.mark.parametrize("meta,extra,words", [
    (META, ["--rate", "0"], "--rate"),
    (META, ["--timestep", "0"], "--timestep"),
    ({**META, "joint_stiffness": "1,soft"}, [], "joint_stiffness"),
    ({**META, "action_scale": "big"}, [], "action_scale"),
    ({**META, "observation_terms_scale": "x"}, [], "observation_terms_scale"),
    ({**META, "observation_terms_history_length": "x"}, [], "observation_terms_history_length"),
])
def test_import_from_onnx_mistakes(tmp_path, capsys, meta, extra, words):
    path = _net(tmp_path / "p.onnx", np.zeros((2, 2)), meta)
    assert main(["import", path, "--model", MODEL, "--out", str(tmp_path / "o"), *extra]) == 2
    assert words in capsys.readouterr().err


@pytest.mark.parametrize("content,words", [(None, "Policy file not found"), (b"junk", "could not be loaded as an ONNX policy")])
def test_import_from_a_missing_or_broken_onnx(tmp_path, capsys, content, words):
    path = tmp_path / "p.onnx"
    if content is not None:
        path.write_bytes(content)
    assert main(["import", str(path), "--model", MODEL, "--out", str(tmp_path / "o")]) == 2
    assert words in capsys.readouterr().err
