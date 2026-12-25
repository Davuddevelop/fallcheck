# The few statistics fallcheck needs: a Wilson interval, the rule of three, and binning.
from __future__ import annotations

import math


def wilson_interval(falls: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a fall rate of `falls` out of `n` runs.

    Why not the textbook p +/- z*sqrt(p(1-p)/n)? With 0 falls it gives [0, 0],
    which claims "certainly never falls". The Wilson interval asks a better
    question: "which true rates would make what we saw not-too-surprising?"
    It stays sensible for small n and for rates near 0 or 1.
    z = 1.96 is the 95% point of the normal curve.
    """
    if n <= 0:
        raise ValueError("need at least one run")
    p = falls / n
    denom = 1 + z * z / n                                # shrinks the interval toward 0.5
    centre = (p + z * z / (2 * n)) / denom               # the interval is not centred on p
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rule_of_three(n: int) -> float:
    """Zero falls in n runs: the true rate is below about 3/n with 95% confidence."""
    return 3.0 / n


def zero_fall_message(n: int) -> str:
    if rule_of_three(n) >= 1:                       # "below about 300%" says nothing
        return f"0 falls in {n} {'run' if n == 1 else 'runs'}: too few to say anything about the true rate."
    return (f"0 falls in {n} runs: the true rate is probably below about "
            f"{100 * rule_of_three(n):.1f}% (rule of three: 3/{n}), not zero.")


def bin_counts(values, fell, lo: float, hi: float, nbins: int = 4):
    """Split [lo, hi] into equal bins. Returns [(bin_lo, bin_hi, runs, falls), ...]."""
    width = (hi - lo) / nbins
    rows = [[lo + i * width, lo + (i + 1) * width, 0, 0] for i in range(nbins)]
    for v, f in zip(values, fell):
        i = min(nbins - 1, max(0, int((v - lo) / width)))  # v == hi goes in the last bin
        rows[i][2] += 1
        rows[i][3] += int(f)
    return [tuple(r) for r in rows]


def paired_difference(fell_a, fell_b, resamples: int = 10000, seed: int = 0):
    """Fall rate of A minus fall rate of B, measured on the SAME conditions, with a 95% bootstrap interval.

    Per run, d = (A fell) - (B fell) is -1, 0 or +1. The difference in rates is just the mean of d.
    Bootstrap: pretend the n runs are the whole world, redraw n runs with replacement many times, and see how much
    the mean of d wobbles. Because d only has three values, a redraw is a single multinomial draw over the three counts.
    Returns (difference, low, high).
    """
    import numpy as np
    d = np.asarray(fell_a, dtype=int) - np.asarray(fell_b, dtype=int)
    n = len(d)
    if n == 0 or n != len(fell_b):
        raise ValueError("need the same, non-zero number of runs for A and B")
    probs = [(d == v).sum() / n for v in (-1, 0, 1)]
    counts = np.random.default_rng(seed).multinomial(n, probs, size=resamples)   # shape (resamples, 3)
    means = (counts[:, 2] - counts[:, 0]) / n                                    # (#A-only falls - #B-only falls) / n
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
