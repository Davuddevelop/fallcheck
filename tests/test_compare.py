# Paired comparison of two policies: same conditions required, counts must add up.
import pytest

from conftest import MODEL, OBS, ROOT
from fallcheck import check
from fallcheck.compare import by_condition, compare, format_by_condition, format_comparison

POLICY = ROOT + "/examples/policy.onnx"


def _run(policy, out, **kw):
    check(MODEL, policy, OBS, runs=12, out_dir=str(out), workers=1, progress=False, render=False, **kw)
    return str(out / "runs.jsonl")


def test_compare_counts_add_up_and_text_is_honest(tmp_path):
    a = _run("examples.policies:zero", tmp_path / "a")
    b = _run(POLICY, tmp_path / "b")
    c = compare(a, b)
    assert c["both"] + c["only_a"] + c["only_b"] + c["neither"] == c["n"] == 12
    assert c["falls_a"] == c["both"] + c["only_a"] and c["falls_b"] == c["both"] + c["only_b"]
    assert c["diff"] == pytest.approx((c["falls_a"] - c["falls_b"]) / 12)
    text = format_comparison(c)
    assert "Difference (A minus B)" in text and "outside it" in text


def test_compare_a_policy_with_itself_is_zero(tmp_path):
    a = _run("examples.policies:zero", tmp_path / "a")
    c = compare(a, a)
    assert c["diff"] == 0.0 and c["only_a"] == c["only_b"] == 0
    assert "cannot tell the two policies apart" in format_comparison(c)


def test_compare_refuses_different_conditions(tmp_path):
    a = _run("examples.policies:zero", tmp_path / "a")
    b = _run("examples.policies:zero", tmp_path / "b", seed_sampling=5)
    with pytest.raises(ValueError, match="identical conditions"):
        compare(a, b)


def test_by_condition_bins_add_up_and_self_comparison_flags_nothing(tmp_path):
    a = _run("examples.policies:zero", tmp_path / "a")
    b = _run(POLICY, tmp_path / "b")
    rows = by_condition(a, b)
    total = compare(a, b)
    for cond in {r["condition"] for r in rows}:
        mine = [r for r in rows if r["condition"] == cond]
        assert sum(r["n"] for r in mine) == 12                       # every run lands in exactly one bin
        assert sum(r["falls_a"] for r in mine) == total["falls_a"]
        assert sum(r["falls_b"] for r in mine) == total["falls_b"]
    same = by_condition(a, a)
    assert not any(r["excludes_zero"] for r in same) and all(r["diff"] == 0 for r in same)
    text = format_by_condition(rows)
    assert "by chance alone" in text and "push_impulse" in text
    assert "no falls in either policy" in format_by_condition(same)
