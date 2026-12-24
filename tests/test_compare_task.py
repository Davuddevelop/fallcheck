# compare must not stay silent when the two runs were given a different task or a different robot.
import json

import pytest

from fallcheck.compare import compare


def runs(path, command=(0.5, 0.0, 0.0), model_hash="aaa"):
    meta = {"type": "meta", "record_format": 1, "policy": "p.onnx", "model_hash": model_hash, "mujoco": "4.2.0",
            "base_seeds": {}, "config": {"observation": [{"term": "command", "scale": 1.0, "value": list(command)}]}}
    rows = [{"type": "run", "run": k, "conditions": {"friction": 0.8}, "fell": False} for k in range(4)]
    path.write_text("".join(json.dumps(x) + "\n" for x in [meta, *rows]))
    return str(path)


def test_a_different_command_is_refused(tmp_path):
    with pytest.raises(ValueError, match="different commands"):
        compare(runs(tmp_path / "a"), runs(tmp_path / "b", command=(0.0, 0.0, 0.0)))


def test_a_different_robot_model_is_said(tmp_path):
    a = runs(tmp_path / "a")
    assert compare(a, runs(tmp_path / "b"))["warnings"] == []
    said = compare(a, runs(tmp_path / "c", model_hash="bbb"))["warnings"]
    assert len(said) == 1 and "robot model file is not the same" in said[0]
