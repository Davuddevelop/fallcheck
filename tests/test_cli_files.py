# The CLI must only claim to have written files that really exist (no phantom worst_fall.gif).
import os

import pytest

from conftest import MODEL, OBS
from fallcheck.cli import main

ARGS = ["--model", MODEL, "--policy", "examples.policies:zero", "--obs", OBS, "--runs", "4", "--workers", "1"]


def _wrote_line(capsys):
    out = capsys.readouterr().out
    return out, next(line for line in out.splitlines() if line.startswith("Wrote:"))


def test_no_render_does_not_claim_a_gif(tmp_path, capsys):
    out_dir = str(tmp_path / "o")
    assert main(["run", *ARGS, "--out", out_dir, "--no-render"]) == 0
    out, wrote = _wrote_line(capsys)
    assert "worst_fall.gif" not in wrote and "runs.jsonl" in wrote and "report.html" in wrote
    assert "No replay GIF was written (--no-render)" in out
    assert not os.path.exists(os.path.join(out_dir, "worst_fall.gif"))


def test_failed_render_does_not_claim_a_gif(tmp_path, capsys, monkeypatch):
    import fallcheck.replay as replay

    def boom(*a, **k):
        open(k["gif"], "wb").write(b"half")           # even a half-written file must be cleaned up
        raise RuntimeError("no OpenGL here")
    monkeypatch.setattr(replay, "replay_case", boom)
    out_dir = str(tmp_path / "o")
    assert main(["run", *ARGS, "--out", out_dir]) == 0
    out, wrote = _wrote_line(capsys)
    assert "worst_fall.gif" not in wrote
    assert "could not render" in out and "could not be rendered" in out
    assert not os.path.exists(os.path.join(out_dir, "worst_fall.gif"))
    assert "no replay rendered" in open(os.path.join(out_dir, "report.md")).read()


def test_stale_gif_from_an_earlier_run_is_removed(tmp_path, capsys):
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    (out_dir / "worst_fall.gif").write_bytes(b"old")
    main(["run", *ARGS, "--out", str(out_dir), "--no-render"])
    assert not (out_dir / "worst_fall.gif").exists()
    assert "worst_fall.gif" not in open(out_dir / "report.html").read()


def test_successful_render_lists_the_gif(tmp_path, capsys):
    try:
        import mujoco
        mujoco.Renderer(mujoco.MjModel.from_xml_path(MODEL), 32, 32)
    except Exception as e:
        pytest.skip(f"no OpenGL available: {e}")
    out_dir = str(tmp_path / "o")
    main(["run", *ARGS, "--out", out_dir])
    out, wrote = _wrote_line(capsys)
    assert "worst_fall.gif" in wrote and os.path.getsize(os.path.join(out_dir, "worst_fall.gif")) > 1000
