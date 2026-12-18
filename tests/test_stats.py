# Checks the Wilson interval against values worked out by hand / published tables.
import math

import pytest

from fallcheck.stats import bin_counts, rule_of_three, wilson_interval, zero_fall_message


def test_wilson_known_values():
    lo, hi = wilson_interval(10, 100)       # textbook example: [0.0552, 0.1744]
    assert lo == pytest.approx(0.0552, abs=5e-4)
    assert hi == pytest.approx(0.1744, abs=5e-4)
    lo, hi = wilson_interval(50, 100)       # symmetric around 0.5
    assert lo == pytest.approx(0.4038, abs=5e-4)
    assert hi == pytest.approx(0.5962, abs=5e-4)


def test_wilson_zero_falls_is_not_zero_width():
    lo, hi = wilson_interval(0, 300)
    assert lo == 0.0
    assert hi == pytest.approx(1.96**2 / (300 + 1.96**2), rel=1e-9)  # closed form for k = 0
    assert 0.012 < hi < 0.013


def test_wilson_all_falls_and_bounds():
    lo, hi = wilson_interval(300, 300)
    assert hi == pytest.approx(1.0, abs=1e-12) and 0.98 < lo < 1.0
    for k in range(0, 21):
        lo, hi = wilson_interval(k, 20)
        eps = 1e-12  # float rounding: for k = n the upper bound is 1 up to the last digit
        assert 0.0 <= lo <= k / 20 + eps and k / 20 - eps <= hi <= 1.0


def test_rule_of_three_message():
    assert rule_of_three(300) == pytest.approx(0.01)
    assert "below about 1.0%" in zero_fall_message(300)


def test_bin_counts():
    rows = bin_counts([0, 1, 2, 3, 4], [0, 0, 1, 1, 1], 0, 4, nbins=4)
    assert [r[2] for r in rows] == [1, 1, 1, 2]     # value 4 == hi lands in the last bin
    assert [r[3] for r in rows] == [0, 0, 1, 2]
    assert math.isclose(rows[0][1], 1.0)


def test_wilson_rejects_zero_runs():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
