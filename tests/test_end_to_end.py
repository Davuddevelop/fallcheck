# One short end-to-end run on the example robot: run, files, report, and bit-for-bit replay.
import os
import re

from conftest import MODEL, OBS
from fallcheck import check
from fallcheck.replay import replay_case


def test_short_run_writes_files_and_replays_exactly(tmp_path):
    out = str(tmp_path / "out")
    res = check(MODEL, "examples.policies:zero", OBS, runs=6, out_dir=out, workers=1, progress=False, render=False)
    assert res.n == 6
    for name in ("runs.jsonl", "report.md", "report.html"):
        assert os.path.getsize(os.path.join(out, name)) > 0
    assert re.search(r"fall(s)? in 6 runs", open(os.path.join(out, "report.md")).read())
    for run in (0, 3):
        _, same = replay_case(os.path.join(out, "runs.jsonl"), run)
        assert same                                   # bit-for-bit on this machine


def test_render_worst_run_to_gif(tmp_path):
    import pytest
    try:                                  # rendering needs OpenGL; skip (not fail) where it is missing
        import mujoco
        mujoco.Renderer(mujoco.MjModel.from_xml_path(MODEL), 32, 32)
    except Exception as e:
        pytest.skip(f"no OpenGL available: {e}")
    out = str(tmp_path / "out")
    check(MODEL, "examples.policies:zero", OBS, runs=3, out_dir=out, workers=1, progress=False, render=True)
    assert os.path.getsize(os.path.join(out, "worst_fall.gif")) > 1000
