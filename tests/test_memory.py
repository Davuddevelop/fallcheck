# The averages stored in a policy: read them, notice an input unlike training, notice two networks joined wrongly.
import numpy as np
import onnx
import pytest
import yaml
from onnx import TensorProto, helper, numpy_helper

import fallcheck.why as why
from conftest import MODEL, OBS, ROOT
from fallcheck.cli import main
from fallcheck.config import load_config
from fallcheck.memory import chain, training_memory

POLICY = f"{ROOT}/examples/policy.onnx"


def _onnx(path, mean, std, weight):
    """obs -> (obs - mean) / std -> weight: the smallest network that carries its averages."""
    const = lambda name, v: numpy_helper.from_array(np.asarray(v, dtype=np.float32), name)
    n, m = np.asarray(weight).shape
    graph = helper.make_graph(
        [helper.make_node("Sub", ["obs", "mean"], ["c"]), helper.make_node("Div", ["c", "std"], ["z"]), helper.make_node("MatMul", ["z", "w"], ["out"])],
        "g", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n])], [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, m])],
        [const("mean", mean), const("std", std), const("w", weight)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return str(path)


@pytest.fixture
def standing(tmp_path):
    """A policy that does nothing and remembers standing upright: gravity (0, 0, -1), everything else 0."""
    cfg, i, mean = load_config(OBS), 0, []
    for k, (name, scale) in enumerate(cfg.obs_terms):
        n = cfg.term_size(name, k)
        mean += [0.0, 0.0, -scale] if name == "projected_gravity" else [0.0] * n
    return _onnx(tmp_path / "p.onnx", mean, np.full(len(mean), 0.2), np.zeros((len(mean), cfg.n_actions)))


def test_averages_are_read_and_absence_is_none(standing):
    mean, std = training_memory(standing)
    assert mean.size == load_config(OBS).obs_dim and std == pytest.approx(0.2) and mean.min() < 0
    assert training_memory(POLICY) is None and training_memory("examples.policies:zero") is None


def test_torchscript_averages_are_read(tmp_path):
    torch = pytest.importorskip("torch")

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("m", torch.tensor([1.0, 2.0, 3.0]))
            self.register_buffer("v", torch.tensor([4.0, 9.0, 16.0]))
            self.f = torch.nn.Linear(3, 2)

        def forward(self, x):
            return self.f(torch.clamp((x - self.m) / (torch.sqrt(self.v) + 1e-8), -5.0, 5.0))
    path = str(tmp_path / "p.pt")
    torch.jit.save(torch.jit.script(Net().eval()), path)
    mean, std = training_memory(path)
    assert mean == pytest.approx([1, 2, 3]) and std == pytest.approx([2, 3, 4])


def test_a_flipped_gravity_is_named_and_a_right_layout_is_not(standing, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(why, "SECONDS", 0.4)
    monkeypatch.setattr(why, "SEEDS", 1)
    assert why.find_why(MODEL, standing, OBS)["memory"] == []
    doc = yaml.safe_load(open(OBS))
    next(t for t in doc["observation"] if t["term"] == "projected_gravity")["scale"] = -1.0
    path = tmp_path / "obs.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    main(["why", "--model", MODEL, "--policy", standing, "--obs", str(path)])
    said = capsys.readouterr().out
    assert "Unlike training" in said and "projected_gravity: for example input" in said and "before anything has moved" in said


def test_two_networks_joined_wrongly(tmp_path, capsys):
    ones = np.ones(4)
    second = _onnx(tmp_path / "second.onnx", np.r_[0, 0, 0.3 * ones], np.r_[1, 1, 0.1 * ones], np.zeros((6, 2)))
    raw = _onnx(tmp_path / "raw.onnx", 0 * ones, ones, 2 * np.eye(4))         # gives numbers around +-2
    assert main(["chain", raw, second, "--at", "2"]) == 1
    assert "probably not used the way training used them" in capsys.readouterr().out
    assert main(["chain", raw, second, "--at", "3"]) == 2                     # does not fit there
    assert "do not fit at input 3" in capsys.readouterr().err
    assert main(["chain", POLICY, second, "--at", "0"]) == 2                  # no averages to compare
    small = _onnx(tmp_path / "small.onnx", 0 * ones, ones, 0.1 * np.eye(4))
    assert main(["chain", small, second, "--at", "2"]) == 0
    assert "does not prove" in capsys.readouterr().out


def test_a_few_bad_outputs_are_not_hidden_by_the_average(tmp_path, capsys):
    ones = np.ones(4)
    second = _onnx(tmp_path / "second.onnx", 0 * ones, ones, np.zeros((4, 2)))
    first = _onnx(tmp_path / "first.onnx", 0 * ones, ones, np.diag([1.0, 1.0, 1.0, 7.0]))    # one output 7 times too big
    r = chain(first, second, 0)
    assert r["distance"] < 4 and r["far"] == 1 and not r["fits"]
    assert main(["chain", first, second, "--at", "0"]) == 1
    assert "1 of 4 are far out" in capsys.readouterr().out
