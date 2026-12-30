"""Exact costs for selecting filters after pooling crossing-conditioned energy.

The sum is unnormalized. A common known denominator changes no rank.
A fifth difference across a threshold, minus the same difference
with zero future values, kills both baseline dictionaries in the test.
"""

from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import comb, lcm

from check_rank import rank

THRESHOLDS = (1, 3)
AXES = tuple(tuple(int(i == j) for i in range(4)) for j in range(4))
DETAILS = ((1, -1, 0, 0), (1, 1, -1, -1))
ZERO = (0,) * 4


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def mix(basis, coefficients):
    return tuple(dot(t, coefficients) for t in zip(*basis, strict=True))


def direct(x, b, h):
    padded = (0,) + x + ZERO
    return sum(
        dot(h, padded[i + 2 : i + 6]) ** 2
        for i in range(len(x))
        if padded[i] <= b < padded[i + 1]
    )


def write(x, basis, pairs):
    bank = {(b, j, k): 0 for b in THRESHOLDS for j, k in pairs}
    for i, a in enumerate(x):
        v = (x + ZERO)[i + 1 : i + 5]
        z = [dot(h, v) for h in basis]
        for b in THRESHOLDS:
            if (x[i - 1] if i else 0) <= b < a:
                for j, k in pairs:
                    bank[b, j, k] += z[j] * z[k]
    return bank


def read(bank, b, c):
    return sum(
        (1 if j == k else 2) * c[j] * c[k] * value
        for (threshold, j, k), value in bank.items()
        if threshold == b
    )


def witnesses():
    """Signed combinations of length-six records, one row per threshold and tail."""
    for b in THRESHOLDS:
        for u, v in combinations_with_replacement(AXES, 2):
            tail = tuple(Q(a + c, 4) for a, c in zip(u, v))
            row = []
            jump = 0
            for i in range(6):
                a = b + Q(i - 2, 8)
                weight = (-1) ** (5 - i) * comb(5, i)
                jump += weight * (a > b)
                row.extend([(weight, (0, a) + tail), (-weight, (0, a) + ZERO)])
            assert jump == 6
            # Each fixed tail annihilates every polynomial through degree four
            # in the swept input. Paired tails have identical threshold bits.
            for m in range(5):
                assert sum(w * x[1] ** m for w, x in row[::2]) == 0
            for (w, x), (t, y) in zip(row[::2], row[1::2], strict=True):
                assert w == -t
                assert all((a > r) == (c > r) for a, c in zip(x, y) for r in THRESHOLDS)
            yield row


def check(basis, diagonal, expected):
    q = len(basis)
    pairs = [
        (i, j)
        for i, j in combinations_with_replacement(range(q), 2)
        if not diagonal or i == j
    ]
    coeffs = [tuple(int(i == j) for i in range(q)) for j in range(q)]
    if not diagonal:
        coeffs.extend(
            tuple(int(k in (i, j)) for k in range(q)) for i, j in pairs if i != j
        )
    queries = [(b, mix(basis, c)) for b in THRESHOLDS for c in coeffs]
    rows = []
    for row in witnesses():
        values = [sum(w * direct(x, b, h) for w, x in row) for b, h in queries]
        scale = lcm(*(v.denominator for v in values))
        rows.append({j: int(v * scale) for j, v in enumerate(values) if v})
    assert rank(rows) == expected == len(queries)
    if not diagonal:
        coeffs.append(tuple(Q((-1) ** j, j + 1) for j in range(q)))
    for record in [(4, -2, 1, 3, -1, 4, 0, 5), (1, 2, 2, -2, 5, 3, 4)]:
        bank = write(record, basis, pairs)
        assert len(bank) == expected
        for b in THRESHOLDS:
            for c in coeffs:
                assert read(bank, b, c) == direct(record, b, mix(basis, c))
    return expected


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    zero_sum = tuple(h[:3] + (-1,) for h in AXES[:3])
    print(
        "All taps, zero sum, two mixed details, two fixed details:",
        check(AXES, False, 20),
        check(zero_sum, False, 12),
        check(DETAILS, False, 6),
        check(DETAILS, True, 4),
    )
