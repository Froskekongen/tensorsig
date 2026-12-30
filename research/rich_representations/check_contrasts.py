"""Exact incremental widths for mixed outputs with shared or separate clocks.

Only products using all three sites are new. All powers and pairs are
already present. Build ordered coefficient rows integrally via shape_rows.
"""

from fractions import Fraction
from itertools import product
from math import comb

from check_rank import rank, shape_rows
from check_recode import archive, clock, decode, direct

SHAPES = ((1, 2), (2, 1), (1, 3))
BASE = tuple((0, d, 2 * d) for d in (1, 2, 3))


def incremental_rank(m, groups, mixing, fixed=False):
    # All t share a denominator so q**m scales each entire mixed output.
    q = m + 2
    center = (1,) * (max(groups) + 1)
    # Vary one group at a time. Linear span of these rows contains all
    # combinations on this grid by adding differences from the center.
    jobs = [center]
    if not fixed:
        for g, p in product(range(len(center)), range(2, q)):
            jobs.append(tuple(p if j == g else 1 for j in range(len(center))))
    rows = []
    for labels in jobs:
        blocks = [
            shape_rows(a, b, labels[g], q, m) for (a, b), g in zip(SHAPES, groups)
        ]
        for word in zip(*blocks, strict=True):
            for weights in mixing:
                rows.append(
                    {
                        k: w * v
                        for col, w in zip(word, weights, strict=True)
                        if w
                        for k, v in col.items()
                        if len(set(k)) == 3
                    }
                )
    return rank(rows)


def verify_ranks():
    # grouping, output weights, expected number of independent combinations
    cases = [
        ((0, 0), ((1, -1),), 1),
        ((0, 1), ((1, -1),), 2),
        ((0, 0), ((1, 0), (0, 1)), 2),
        ((0, 0, 1), ((1, -1, 1),), 2),
        ((0, 0, 1), ((1, -1, 1), (1, 1, 0)), 3),
        ((0, 0, 0), ((1, 2, 3), (2, 4, 6)), 1),
    ]
    totals = [0] * len(cases)
    for m in range(1, 7):
        for j, (groups, weights, k) in enumerate(cases):
            measured = incremental_rank(m, groups, weights)
            assert measured == k * comb(m - 1, 2)
            if m <= 4:
                totals[j] += measured
        assert incremental_rank(m, (0, 0), ((1, -1),), fixed=True) == comb(m - 1, 2)
    assert totals == [4, 8, 8, 8, 12, 4]
    print("Six mixed-output families through degree six passed")
    print(
        "Depth-four additions for contrast shared, independent, and separate reports:",
        totals[:3],
    )


def verify_contrast():
    # Store four extra differences before knowing t. The existing powers
    # and lag pairs remain in the base. No separate triple values survive.
    u = (3, -2, 1, 4, 0, -3, 5, 2, -1)
    bank = archive(u, BASE, 4)
    left, right = (0, 1, 3), (0, 2, 3)
    x = archive(u, [left], 4)
    y = archive(u, [right], 4)
    delta = {
        k: v - y[tuple(2 if s == 1 else s for s in k)]
        for k, v in x.items()
        if len(set(k)) == 3
    }
    assert len(bank) == 46 and len(delta) == 4 and not (delta.keys() & bank.keys())
    del x, y
    # Place the difference on the left and zero the right triples.
    # Both reports use their actual pair terms and their difference is exact.
    zero = {tuple(2 if s == 1 else s for s in k): 0 for k in delta}
    for t in [Fraction(1, 7), Fraction(1, 2), Fraction(4, 5)]:
        table = clock(t)
        lhs = decode(bank | delta, left, table, 4)
        rhs = decode(bank | zero, right, table, 4)
        a, b = direct(u, left, table, 4), direct(u, right, table, 4)
        assert all(lhs[w] - rhs[w] == a[w] - b[w] for w in a)
    print("46 + 4 stored values reproduced all 30 contrast words at three later clocks")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    verify_ranks()
    verify_contrast()
