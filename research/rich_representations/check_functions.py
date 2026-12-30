"""Exact checks of site products, translated widths and post-hoc coding.

Run .venv/bin/python -B research/rich_representations/check_functions.py (3.12+).
The input is a scalar record. Every site generator is zero at the padding value.
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from math import lcm, prod

from check_rank import rank
from check_recode import anchor, archive, clock, decode, direct

M = 4
SUPPORTS = [(0, d, 2 * d) for d in (1, 2, 3)]
PATTERNS = {
    k: sorted({anchor(t) for s in SUPPORTS for t in combinations(s, k)})
    for k in (1, 2, 3)
}
GRID = range(16)


def bins(x):
    return (int(0 < x <= 5), int(5 < x <= 10), int(x > 10))


def hinges(x):
    return tuple(
        max(0, x - a) ** m if a else x**m for m in range(1, M + 1) for a in (0, 5, 10)
    )


def harmonics(t):
    """Return cos(m theta)-1, sin(m theta), with t=tan(theta/2)."""
    c, s = Q(1 - t * t, 1 + t * t), Q(2 * t, 1 + t * t)
    u, v, out = 1, 0, []
    for _ in range(M):
        u, v = u * c - v * s, u * s + v * c
        out.extend((u - 1, v))
    return tuple(out)


def integers(row):
    scale = lcm(*(v.denominator for v in row.values()))
    return {i: v.numerator * (scale // v.denominator) for i, v in row.items() if v}


def check_site(basis, cost):
    """Compare all generator products with the claimed nested spans on the grid."""
    rows = [basis(x) for x in GRID]
    assert not any(rows[0]) and len(cost) == len(rows[0])
    generators = list(zip(*rows))[: cost.count(1)]
    products = []
    for m in range(1, M + 1):
        for factors in combinations_with_replacement(generators, m):
            products.append(integers(dict(enumerate(map(prod, zip(*factors))))))
        size = sum(c <= m for c in cost)
        proposed = [integers(dict(enumerate(col))) for col in list(zip(*rows))[:size]]
        assert rank(products) == rank(proposed) == rank(products + proposed) == size


def keys(cost):
    for k, patterns in PATTERNS.items():
        for labels in product(range(len(cost)), repeat=k):
            if sum(cost[j] for j in labels) <= M:
                for sites in patterns:
                    yield sites, labels


def check_pool(basis, nodes, cost, widths):
    """Evaluate all independent columns on actual length-seven sparse records.

    One witness per key, with site j carrying nodes[label_j]. Only subsets
    of its occupied sites can contribute. Sum common translates in each row.
    Omitting the common denominator does not affect the rank.
    """
    index = {key: i for i, key in enumerate(keys(cost))}
    labels_by_size = {
        k: {labels for sites, labels in index if len(sites) == k} for k in PATTERNS
    }
    values = [basis(x) for x in nodes]

    def rows():
        for sites, labels in index:
            record = {s: values[j] for s, j in zip(sites, labels)}
            row = Counter()
            for k in range(1, len(sites) + 1):
                for subset in combinations(sites, k):
                    pattern = anchor(subset)
                    for js in labels_by_size[k]:
                        row[index[pattern, js]] += prod(
                            record[s][j] for s, j in zip(subset, js)
                        )
            yield integers(row)

    counts = tuple(
        sum(sum(cost[j] for j in js) <= m for _, js in index) for m in range(1, M + 1)
    )
    assert counts == widths and rank(rows()) == len(index)


def powers(basis, mix, cost):
    """Expand each power of a new linear combination on the site basis."""
    mat = []
    for x in GRID:
        b = basis(x)
        h = sum(w * v for w, v in zip(mix, b))
        mat.append([Q(v) for v in b] + [Q(h**m) for m in range(1, M + 1)])
    for j in range(len(cost)):
        p = next(i for i in range(j, len(mat)) if mat[i][j])
        mat[j], mat[p] = mat[p], mat[j]
        mat[j] = [x / mat[j][j] for x in mat[j]]
        for i, row in enumerate(mat):
            if i != j and row[j]:
                mat[i] = [a - row[j] * b for a, b in zip(row, mat[j])]
    assert not any(any(row) for row in mat[len(cost) :])
    out = {}
    for m in range(1, M + 1):
        column = len(cost) + m - 1
        out[m] = {
            i: row[column] for i, row in enumerate(mat[: len(cost)]) if row[column]
        }
        assert all(cost[i] <= m for i in out[m])
    return out


def write_record(u, basis, cost):
    rows = list(map(basis, u))
    return {
        (sites, js): Q(
            sum(
                prod(rows[i + s][j] for s, j in zip(sites, js))
                for i in range(len(u) - sites[-1])
            ),
            len(u) + 2,
        )
        for sites, js in keys(cost)
    }


def read_record(bank, coeff):
    """Reconstitute divided-by-(n+2) raw moments. No original input needed."""
    out = {}
    # Raw powers have one basis element of each cost m=1,...,M.
    for sites, indices in keys(range(1, M + 1)):
        orders = tuple(j + 1 for j in indices)
        k = tuple(s for s, m in zip(sites, orders) for _ in range(m))
        total = 0
        for terms in product(*(coeff[m].items() for m in orders)):
            labels, weights = zip(*terms)
            total += prod(weights) * bank[sites, labels]
        out[k] = total
    return out


def check_family(basis, nodes, cost, widths):
    check_site(basis, cost)
    check_pool(basis, nodes, cost, widths)
    u = (-2, 0, Q(1, 2), 5, 7, 10, Q(23, 2), 14, 3)
    stored = write_record(u, basis, cost)
    for mix in [(1, -2, 3), (-3, 1, 2)]:
        mix = mix[: cost.count(1)]
        got = read_record(stored, powers(basis, mix, cost))
        ref = [sum(w * b for w, b in zip(mix, basis(x))) for x in u]
        assert got == archive(ref, SUPPORTS, M)
        for sites in SUPPORTS:
            table = clock(Q(sites[1], 5))
            assert decode(got, sites, table, M) == direct(ref, sites, table, M)
    print(basis.__name__, widths, "verified two mixes and 180 ordered coordinates")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    check_family(bins, [1, 6, 11], [1] * 3, (3, 48, 129, 129))
    check_family(
        hinges,
        [i + a for i in range(1, 5) for a in (0, 5, 10)],
        [m for m in range(1, 5) for _ in range(3)],
        (3, 51, 225, 606),
    )
    check_family(
        harmonics,
        range(1, 9),
        [m for m in range(1, 5) for _ in range(2)],
        (2, 24, 90, 224),
    )
