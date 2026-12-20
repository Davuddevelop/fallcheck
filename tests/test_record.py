# The record check: a good file passes, an edited or directed one fails, --share removes local paths.
import json
import pytest
from fallcheck.record import _base_name, _is_absolute, share_copy, validate
from fallcheck.sampling import derive_seed, sample_conditions, STREAM_SAMPLING, STREAM_SIM, STREAM_POLICY
from types import SimpleNamespace
from fallcheck.config import CONDITIONS

BOX = {"push_impulse": [0, 5], "push_yaw_deg": [0, 360], "push_time": [0.5, 1.5], "slope_deg": [0, 10],
       "payload_kg": [0, 2], "friction": [0.5, 1.0], "motor_weakness_pct": [0, 15]}


def make(path, n=5, tamper=False):
    meta = {"type": "meta", "record_format": 1, "fallcheck": "0.1.0", "mujoco": "x", "python": "x", "numpy": "x",
            "onnxruntime": "x", "config_hash": "h", "config": {"box": BOX}, "model": "/home/me/robot.xml",
            "model_hash": "h", "policy": "/home/me/p.onnx", "policy_hash": "h", "obs": "/home/me/obs.yaml",
            "runs": n, "base_seeds": {"sampling": 0, "sim": 0, "policy": 0}}
    rows = [meta]
    for i in range(n):
        seeds = {"sampling": derive_seed(0, STREAM_SAMPLING, i), "sim": derive_seed(0, STREAM_SIM, i),
                 "policy": derive_seed(0, STREAM_POLICY, i)}
        c = sample_conditions(SimpleNamespace(box=BOX), seeds["sampling"]).to_dict()
        if tamper and i == 2:
            c["push_impulse"] = 4.99
        rows.append({"type": "run", "run": i, "conditions": c, "seeds": seeds, "fell": False, "fall_time": None,
                     "max_tilt_deg": 1.0, "requested_impulse": c["push_impulse"], "delivered_impulse": 0.0,
                     "steps": 250, "final_hash": "a"})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_good_file(tmp_path):
    f = tmp_path / "runs.jsonl"; make(f)
    bad, warn = validate(str(f))
    assert bad == [] and len(warn) == 3


def test_edited_conditions_fail(tmp_path):
    f = tmp_path / "runs.jsonl"; make(f, tamper=True)
    bad, _ = validate(str(f))
    assert any("uniform sampling" in b for b in bad)


def test_share_removes_paths(tmp_path):
    f = tmp_path / "runs.jsonl"; make(f)
    out = share_copy(str(f), str(tmp_path / "share.jsonl"))
    bad, warn = validate(out)
    assert bad == [] and warn == []
    assert "/home/me" not in open(out).read()
    with pytest.raises(ValueError):
        share_copy(str(f), out)


def test_paths_from_any_system():
    # Python 3.13 on Windows no longer calls "/home/me/x" absolute, so the check must not depend on the host.
    assert _is_absolute("/home/me/robot.xml") and _is_absolute("C:\\Users\\me\\robot.xml")
    assert not _is_absolute("robot.xml")
    assert _base_name("/home/me/robot.xml") == "robot.xml" == _base_name("C:\\Users\\me\\robot.xml")
