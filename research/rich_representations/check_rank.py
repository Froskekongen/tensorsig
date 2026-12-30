"""Exact scalar checks for zero-extended pooled triples at several spacings.

Run with Python 3.12+ and no packages. The column for sorted offsets k
starting at 0 is the sum over translates of the monomial, divided by the
product of factorials of the multiplicities in k. No constant is included.
Each ordered shape (a,b) has an independent interior clock p/q. The first
checks specialize to shapes (d,d). The temporal endpoints are the
two coordinate vectors. Multiplication of degree-m rows by q**m keeps
all arithmetic integral.
"""

from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, combinations_with_replacement, product
from math import comb, factorial, gcd, prod


def rank(rows):
    """Sparse fraction-free row elimination over the rationals."""
    pivots = {}
    for row in rows:
        while row:
            k = max(row)
            if k not in pivots:
                g = gcd(*row.values())
                pivots[k] = {j: v // g for j, v in row.items()}
                break
            pivot = pivots[k]
            reduced = {j: pivot[k] * v for j, v in row.items()}
            for j, v in pivot.items():
                reduced[j] = reduced.get(j, 0) - row[k] * v
            row = {j: v for j, v in reduced.items() if v}
    return len(pivots)


def rows_at(d, p, q, m):
    """Expand every ordered word in the three segment exponentials."""
    assert d > 0 and 0 < p < q
    for w in product((0, 1), repeat=m):
        row = Counter()
        for i in range(m + 1):
            for j in range(i, m + 1):
                if any(w[:i]) or not all(w[j:]):
                    continue
                r = sum(w[i:j])
                offsets = (0,) * i + (d,) * (j - i) + (2 * d,) * (m - j)
                key = tuple(k - offsets[0] for k in offsets)
                row[key] += q ** (i + m - j) * (q - p) ** (j - i - r) * p**r
        yield row


def missing(d, p, q, m):
    """Candidate local kernel columns, multiplied by q."""
    for i in range(1, m - 1):
        a, b = (0,) * i, (2 * d,) * (m - i - 1)
        yield {a + (d,) + b: q, a + (0,) + b: p - q, a + (2 * d,) + b: -p}


def check(clocks, depth):
    gaps = set(clocks)
    terminals = {d for d in gaps if 2 * d not in gaps}
    lags = gaps | {2 * d for d in gaps}
    total = single = augmented = 0
    for m in range(1, depth + 1):
        rows = [r for d, (p, q) in clocks.items() for r in rows_at(d, p, q, m)]
        keys = set().union(*rows)
        width = 1 + len(lags) * (m - 1) + len(gaps) * comb(m - 1, 2)
        assert len(keys) == width
        # The only shared pairs that can vary in a local kernel have lag 2d.
        kernels = [k for d in terminals for k in missing(d, *clocks[d], m)]
        defect = len(terminals) * max(m - 2, 0)
        assert rank(kernels) == defect
        for col in kernels:
            assert col.keys() <= keys
            assert all(sum(r.get(j, 0) * v for j, v in col.items()) == 0 for r in rows)
        actual = rank(rows)
        assert actual == width - defect
        # A minimal alternative reads just m-2 long-lag pairs per terminal.
        pairs = [
            {(0,) * j + (2 * d,) * (m - j): 1}
            for d in terminals
            for j in range(1, m - 1)
        ]
        assert len(pairs) == defect and rank(rows + pairs) == width
        # A second distinct clock only at the terminal gaps suffices.
        extra = [r for d in terminals for r in rows_at(d, 4, 5, m)]
        assert all(5 * clocks[d][0] != 4 * clocks[d][1] for d in terminals)
        joint = rank(rows + extra)
        assert joint == width
        total += width
        single += actual
        augmented += joint
    return total, single, augmented


def check_pool(u, d, p, q, depth):
    """Independently multiply q-scaled segments, storing m! times each word."""
    words = [w for m in range(1, depth + 1) for w in product((0, 1), repeat=m)]
    summed = Counter()
    for i in range(-2 * d, len(u)):
        x, y, z = [u[j] if 0 <= j < len(u) else 0 for j in (i, i + d, i + 2 * d)]
        sig = Counter({(): 1})
        for v in ((q * x, 0), ((q - p) * y, p * y), (0, q * z)):
            for w in reversed(words):
                sig[w] += sum(
                    comb(len(w), j) * sig[w[:j]] * prod(v[k] for k in w[j:])
                    for j in range(len(w))
                )
        summed.update(sig)
    for m in range(1, depth + 1):
        for w, row in zip(product((0, 1), repeat=m), rows_at(d, p, q, m), strict=True):
            value = 0
            for key, coeff in row.items():
                factor = factorial(m) // prod(
                    factorial(a) for a in Counter(key).values()
                )
                value += (
                    factor
                    * coeff
                    * sum(prod(u[i + k] for k in key) for i in range(len(u) - key[-1]))
                )
            assert value == summed[w]


@cache
def shape_rows(a, b, p, q, m):
    """Direct tensor expansion at the three sites 0, a, a+b."""
    assert min(a, b) > 0 and 0 < p < q
    sites = (0, a, a + b)
    # Nonzero entries of the scaled temporal rows in the endpoint basis.
    axes = (((0, q),), ((0, q - p), (1, p)), ((1, q),))
    rows = {w: Counter() for w in product((0, 1), repeat=m)}
    for seq in combinations_with_replacement(range(3), m):
        key = tuple(sites[i] - sites[seq[0]] for i in seq)
        for factors in product(*(axes[i] for i in seq)):
            word, entries = zip(*factors)
            rows[word][key] += prod(entries)
    return tuple(rows.values())


def check_shapes(clocks, depth):
    """Test the predicted intersection dimension against all ordered words."""
    adjacent = {gap for shape in clocks for gap in shape}
    spans = {a + b for a, b in clocks}
    multiplicity = {
        span: len({Fraction(*t) for shape, t in clocks.items() if sum(shape) == span})
        for span in spans - adjacent
    }
    total = single = 0
    for m in range(1, depth + 1):
        rows = [
            row
            for (a, b), (p, q) in clocks.items()
            for row in shape_rows(a, b, p, q, m)
        ]
        width = 1 + len(spans | adjacent) * (m - 1) + len(clocks) * comb(m - 1, 2)
        assert len(set().union(*rows)) == width
        defect = sum(max(0, m - 1 - s) for s in multiplicity.values())
        actual = rank(rows)
        assert actual == width - defect
        # The product of the distinct linear factors has nonzero constant.
        # Reading the first coefficients determines the quotient recursively.
        pairs = [
            {(0,) * j + (span,) * (m - j): 1}
            for span, s in multiplicity.items()
            for j in range(1, m - s)
        ]
        assert len(pairs) == defect and rank(rows + pairs) == width
        total += width
        single += actual
    return total, single


def test_shapes():
    shapes = [(a, span - a) for span in range(2, 5) for a in range(1, span)]
    for n in range(1, len(shapes) + 1):
        for sub in combinations(shapes, n):
            check_shapes(dict.fromkeys(sub, (1, 2)), 6)
            check_shapes({(a, b): (a, a + b) for a, b in sub}, 6)
    print(
        "63 nonempty shape sets, midpoint and geometric clocks, through degree 6 passed"
    )
    common = [(1, 3), (2, 2), (3, 1)]
    midpoint = check_shapes(dict.fromkeys(common, (1, 2)), 4)
    geometric = check_shapes({(a, b): (a, a + b) for a, b in common}, 4)
    mixed = check_shapes({(1, 3): (1, 2), (2, 2): (2, 4), (3, 1): (3, 4)}, 4)
    assert (midpoint, mixed, geometric) == ((40, 37), (40, 39), (40, 40))
    print(
        "Span 4 through degree 4 (full, one, two, three distinct labels):",
        (40, 37, 39, 40),
    )
    extended = [(d, d) for d in range(1, 33)]
    for d in range(1, 9):
        extended.extend([(d, 2 * d), (2 * d, d)])
    result = check_shapes(dict.fromkeys(extended, (1, 2)), 4)
    assert result == (484, 436)
    print("48 shapes through degree 4 (full, midpoint):", result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    for n in range(1, 7):
        for gaps in combinations(range(1, 7), n):
            check({d: (d, 7) for d in gaps}, 5)
    print("63 nonempty gap sets through degree 5 passed")
    for d in range(1, 7):
        check_pool([(-1) ** i * (i + 1) for i in range(2 * d + 1)], d, d, 7, 5)
    print("6 minimum-length padded records matched direct ordered products")
    result = check(dict.fromkeys(range(1, 33), (1, 2)), 4)
    assert result == (420, 372, 420)
    print("Gaps 1–32 through degree 4 (full, Pascal, augmented):", result)
    test_shapes()
