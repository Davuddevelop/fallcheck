# The check for a new version: what turns it red, what does not, and where it finds the last version.
import os
import subprocess

import pytest

from conftest import MODEL, OBS, ROOT
from fallcheck.cli import main
from fallcheck.gate import decide, from_git, gate, sign_test, summary

POLICY, ZERO = "examples/policy.onnx", "examples.policies:zero"


def test_sign_test_matches_coin_tosses_counted_by_hand():
    assert sign_test(0, 0) == 1.0
    assert sign_test(4, 0) == pytest.approx(2 / 16)           # luck does this 1 time in 8: not a finding
    assert sign_test(6, 0) == pytest.approx(2 / 64)
    assert sign_test(3, 1) == sign_test(1, 3) == pytest.approx(2 * 5 / 16)


@pytest.mark.parametrize("new,old,verdict", [(4, 0, "no difference found"), (6, 0, "worse"), (0, 6, "better"), (12, 6, "no difference found"),
                                             (20, 6, "worse"), (0, 0, "no difference found")])
def test_the_table_in_the_docs(new, old, verdict):
    assert decide({"only_a": new, "only_b": old}) == verdict


def test_equally_good_policies_rarely_turn_it_red():
    """Exact, for every number of coin tosses up to 200: never more than 1 in 40."""
    from math import comb
    for n in range(1, 201):
        red = sum(comb(n, k) for k in range(n + 1) if decide({"only_a": k, "only_b": n - k}) == "worse") / 2 ** n
        assert red <= 0.025


def run(tmp_path, *args):
    return main(["gate", "--model", MODEL, "--obs", OBS, "--runs", "200", "--no-render", "--out", str(tmp_path / "g"), *args])


def test_red_for_worse_green_for_better_and_written_for_github(tmp_path, monkeypatch, capsys):
    page = tmp_path / "page.md"
    page.write_text("earlier step\n")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    assert run(tmp_path, "--policy", ZERO, "--baseline", POLICY) == 1
    text = page.read_text()
    assert text.startswith("earlier step\n") and "the new policy falls more" in text and "does not show that a robot is safe" in " ".join(text.split())
    assert run(tmp_path, "--policy", POLICY, "--baseline", ZERO) == 0
    assert "falls less" in capsys.readouterr().out


def test_the_last_version_comes_from_git(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "p").mkdir(parents=True)
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=repo, check=True, capture_output=True)
    git("init", "-q")
    (repo / "p" / "walk.onnx").write_bytes(b"\x00old\r\n\xff")
    git("add", "."), git("commit", "-qm", "one")
    (repo / "p" / "walk.onnx").write_bytes(b"new")
    monkeypatch.chdir(repo)
    assert open(from_git("HEAD", "p/walk.onnx", str(tmp_path)), "rb").read() == b"\x00old\r\n\xff"      # byte for byte
    monkeypatch.chdir(repo / "p")
    assert open(from_git("HEAD", "walk.onnx", str(tmp_path)), "rb").read() == b"\x00old\r\n\xff"        # from a subfolder too
    assert from_git("HEAD", "brand_new.onnx", str(tmp_path)) is None
    for bad in ("nope", "--output=/tmp/x", "HEAD; echo hi"):
        with pytest.raises(ValueError):
            from_git(bad, "walk.onnx", str(tmp_path))
    with pytest.raises(ValueError, match="outside"):
        from_git("HEAD", str(tmp_path / "elsewhere.onnx"), str(tmp_path))


def test_a_new_file_and_an_unchanged_file_pass_and_say_so(tmp_path):
    common = dict(runs=3, out_dir=str(tmp_path / "g"), workers=1, render=False, progress=False)
    same = gate(MODEL, POLICY, OBS, baseline=POLICY, **common)
    assert same["verdict"] == "same file" and "did not change" in summary(same)
    text = summary({"verdict": "nothing to compare", "runs": 3, "falls_new": 0})
    assert "tested but not compared" in text


def test_mistakes_are_errors_not_green(tmp_path, capsys):
    pointer = tmp_path / "walk.onnx"
    pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\n")
    assert run(tmp_path, "--policy", POLICY) == 2                                                    # nothing to compare with was named
    assert run(tmp_path, "--policy", ZERO, "--baseline-ref", "HEAD") == 2                            # code has no earlier file
    assert run(tmp_path, "--policy", str(pointer), "--baseline", POLICY) == 2
    assert "lfs: true" in capsys.readouterr().err


def test_action_never_puts_an_input_into_a_script():
    """${{ }} inside a run: block would let a crafted value run as a command."""
    import yaml
    doc = yaml.safe_load(open(os.path.join(ROOT, "action.yml"), encoding="utf-8"))
    for step in doc["runs"]["steps"]:
        assert "${{" not in step.get("run", "")
