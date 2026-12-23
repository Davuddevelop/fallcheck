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
        _, same = replay_case(os.path.join(out, "runs.jsonl"), run, policy="examples.policies:zero")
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


def test_a_runs_file_cannot_choose_code_to_run(tmp_path, monkeypatch):
    """Runs files are meant to be shared. One that names a Python policy must not get it imported by being replayed."""
    import json
    import pytest
    out = str(tmp_path / "out")
    check(MODEL, "examples.policies:zero", OBS, runs=2, out_dir=out, workers=1, progress=False, render=False)
    path = os.path.join(out, "runs.jsonl")
    lines = open(path).read().splitlines()
    meta = {**json.loads(lines[0]), "policy": "planted:f", "policy_hash": None}
    open(path, "w").write("\n".join([json.dumps(meta), *lines[1:]]) + "\n")
    (tmp_path / "planted.py").write_text(f"open({str(tmp_path / 'ran')!r}, 'w').write('x')\ndef f(o): return [0] * 12\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="--policy planted:f"):
        replay_case(path, 0, model=MODEL, obs=OBS)
    assert not (tmp_path / "ran").exists()


def test_a_condition_held_at_one_value_is_left_out_of_the_report(tmp_path):
    out = str(tmp_path / "out")
    obs = tmp_path / "obs.yaml"
    obs.write_text(open(OBS).read() + "\nbox:\n  slope_deg: [0.0, 0.0]\n  friction: [0.8, 0.8]\n")
    check(MODEL, "examples.policies:zero", str(obs), runs=8, out_dir=out, workers=1, progress=False, render=False)
    md, page = open(os.path.join(out, "report.md")).read(), open(os.path.join(out, "report.html")).read()
    assert "**Ground slope**" not in md and "<h3>Ground slope" not in page and "<h3>Extra payload" in page



def test_the_report_gives_the_interval_of_the_fall_rate(tmp_path):
    """The interval in report.html and report.md once showed the last condition's range instead."""
    from fallcheck.report import summarize
    from fallcheck.runner import read_runs
    from fallcheck.stats import wilson_interval
    res = check(MODEL, "examples.policies:zero", OBS, runs=20, out_dir=str(tmp_path), render=False, workers=1)
    s = summarize(*read_runs(str(tmp_path / "runs.jsonl")))
    assert (s["lo"], s["hi"]) == wilson_interval(res.falls, res.n) == res.interval
    low, high = (f"{100 * v:.1f}%" for v in res.interval)
    assert f"between {low} and {high}" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert f"{low} to {high}" in (tmp_path / "report.md").read_text(encoding="utf-8")
