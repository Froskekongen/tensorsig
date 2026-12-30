"""Exact finite filter checks. Run python3 -B research/rich_representations/check_filters.py.

The first checks use zero extension and every integer anchor. The last
two use periodic inputs, with no padding or cropping. No data is needed.
"""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb, lcm, prod

from check_rank import rank
from check_recode import anchor, archive, clock, decode, direct

SUPPORT = (tuple(range(6)),)
HAAR = (1, 1, -1, -1)


def filtered_product(bank, factors):
    """Pool a product of (shift, taps) filters from translated raw moments."""
    choices = [[(lag + j, v) for j, v in enumerate(taps) if v] for lag, taps in factors]
    coeff = Counter()
    for term in product(*choices):
        offsets, values = zip(*term)
        coeff[anchor(sorted(offsets))] += prod(values)
    return sum(c * bank[k] for k, c in coeff.items() if c)


def sample(u, start, taps):
    return sum(v * u[start + j] for j, v in enumerate(taps) if 0 <= start + j < len(u))


def check_replay():
    u = (2, -1, 3, 0, -2, 5, -4, 1, 2)
    bank = archive(u, SUPPORT, 4)
    assert len(bank) == 84
    # Three consecutive outputs of a four-tap filter occupy six raw sites.
    sites = (0, 1, 2)
    fine = (1, -1)
    blur = tuple(Fraction(c, 4) for c in (1, 2, 1))
    count = 0
    for taps in (fine, HAAR, blur):
        # The filtered archive keeps the original denominator n+2.
        moments = {
            k: filtered_product(bank, [(j, taps) for j in k])
            for k in bank
            if k[-1] <= 2
        }
        # Reference filter on the signal including its nonzero tails.
        v = tuple(sample(u, i, taps) for i in range(1 - len(taps), len(u)))
        scale = Fraction(len(v) + 2, len(u) + 2)
        for t in (Fraction(1, 2), Fraction(4, 5)):
            got = decode(moments, sites, clock(t), 4)
            ref = direct(v, sites, clock(t), 4)
            assert got == {w: scale * value for w, value in ref.items()}
            count += len(got)
    # Multiply at a common anchor before pooling, using different filters.
    for factors in (
        ((0, fine), (1, HAAR), (2, blur)),
        ((0, fine), (0, fine), (2, HAAR), (2, HAAR)),
    ):
        ref = sum(
            prod(sample(u, i + j, taps) for j, taps in factors)
            for i in range(-5, len(u))
        )
        assert ref != 0 and filtered_product(bank, factors) == Fraction(ref, len(u) + 2)
    print(
        f"{len(bank)} raw moments reproduced {count} filtered words and two interactions"
    )


def check_modulus():
    # Isolated pulses have the same power sums through four but differ in L1.
    amplitudes = ((-2,) + (0,) * 10 + (2,) * 5, (-1,) * 5 + (1,) * 10 + (3,))
    x, y = [
        tuple(a for v in pulses for a in (v, 0, 0, 0, 0, 0)) for pulses in amplitudes
    ]
    assert archive(x, SUPPORT, 4) == archive(y, SUPPORT, 4)
    totals = [sum(abs(sample(u, i, HAAR)) for i in range(-3, len(u))) for u in (x, y)]
    assert totals == [48, 72]
    print("Identical six-site moments through four, Haar absolute sums 48 and 72")


def check_tap_family():
    """Finite witnesses for sums of rho(x_i + t*x_{i+1}) including both tails."""

    def width(rho):
        rows = []
        for u, v in product(range(-11, 12), (-1, 0, 1)):
            values = [rho(t * u) + rho(u + t * v) + rho(v) for t in range(1, 11)]
            scale = lcm(*(a.denominator for a in values))
            rows.append({j: int(scale * a) for j, a in enumerate(values) if a})
        return rank(rows)

    for p in range(1, 9):
        assert width(lambda z, p=p: z**p) == p
        if p >= 2:
            assert width(lambda z, p=p: z**p + z) == p + 1
    assert width(lambda z: Fraction(z * z, 1 + z * z)) == 10
    assert width(abs) == 10
    print("Two-tap ranks passed through power eight, absolute value and saturation")


def cyclic(u, sites):
    return sum(prod(u[(i + j) % len(u)] for j in sites) for i in range(len(u)))


def check_diffusion(n):
    # T = (shift^-1 + 2I + shift)/4. Since T is self-adjoint, the
    # coefficients of 16**j ||T**j u||² come from (shift^-1 + 2I + shift)**(2j).
    u = tuple((i * i + 3 * i) % 11 - 4 for i in range(n))
    d = n // 2
    autocorr = [cyclic(u, (0, k)) for k in range(d + 1)]
    rows = []
    v = u
    for j in range(d + 4):
        row = Counter()
        for a in range(4 * j + 1):
            lag = (a - 2 * j) % n
            row[min(lag, n - lag)] += comb(4 * j, a)
        assert sum(c * autocorr[k] for k, c in row.items()) == sum(x * x for x in v)
        rows.append(row)
        v = tuple(v[i - 1] + 2 * v[i] + v[(i + 1) % n] for i in range(n))
    assert rank(rows[: d + 1]) == rank(rows) == d + 1


def check_homometric():
    traces = [
        tuple(int(i in s) for i in range(12)) for s in ({0, 1, 4, 6}, {0, 1, 3, 7})
    ]
    for u in traces:
        assert [cyclic(u, (0, j)) for j in range(7)] == [4, 1, 1, 1, 1, 1, 2]
    assert [cyclic(u, (0, 1, 4)) for u in traces] == [1, 0]
    detail = [
        [sum(v * u[(i + j) % 12] for j, v in enumerate(HAAR)) for i in range(12)]
        for u in traces
    ]
    assert [sum(x * x for x in seq) for seq in detail] == [12, 12]
    assert [sum(map(abs, seq)) for seq in detail] == [8, 10]
    print(
        "Identical cyclic correlations, cubic sums 1 and 0, Haar absolute sums 8 and 10"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    check_replay()
    check_modulus()
    check_tap_family()
    for n in range(3, 33):
        check_diffusion(n)
    print("Periodic diffusion energy ranks floor(n/2)+1 passed for n=3..32")
    check_homometric()
