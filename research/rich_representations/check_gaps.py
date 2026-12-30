"""Exact finite test of the membership criterion in coverage.md.

All real-valued functions on the 81 length-four ternary records are
vectors in R^81. The archive contains a free intercept, the sums of
x and x^2, and the adjacent lag product. Integer constraints below
test geometry, translation and available pair response independently.
"""

from collections import Counter
from itertools import product

from check_rank import rank

RECORDS = list(product(range(3), repeat=4))


def difference(x):
    """Linear functional evaluating the component on the support of x."""
    signs = {0: 1}
    for j, v in enumerate(x):
        if v:
            step = v * 3 ** (3 - j)
            signs = {
                **{k: -w for k, w in signs.items()},
                **{k + step: w for k, w in signs.items()},
            }
    return Counter(signs)


def constraints():
    rows = dict(geometry=[], position=[], response=[])
    for x in RECORDS[1:]:
        sites = [i for i, v in enumerate(x) if v]
        if sites[-1] - sites[0] > 1:
            rows["geometry"].append(difference(x))
            continue
        if sites[0]:
            base = x[sites[0] :] + (0,) * sites[0]
            row = difference(x)
            row.subtract(difference(base))
            rows["position"].append(row)
        elif len(sites) == 2 and x[:2] != (1, 1):
            # For a,b in {1,2}, the pair response must be a*b times
            # the (1,1) response. The two single-site powers are free.
            row = difference(x)
            row.subtract(
                {i: x[0] * x[1] * v for i, v in difference((1, 1, 0, 0)).items()}
            )
            rows["response"].append(row)
    return {
        kind: [{k: v for k, v in row.items() if v} for row in block]
        for kind, block in rows.items()
    }


def values(f):
    return {j: f(x) for j, x in enumerate(RECORDS)}


def main():
    blocks = constraints()
    rows = sum(blocks.values(), [])
    archive = [
        values(f)
        for f in (
            lambda x: 1,
            sum,
            lambda x: sum(a * a for a in x),
            lambda x: sum(a * b for a, b in zip(x, x[1:])),
        )
    ]
    assert rank([{k: v for k, v in g.items() if v} for g in archive]) == 4
    assert rank(rows) == len(rows) == 77

    def missing(g):
        return {
            kind
            for kind, block in blocks.items()
            if any(sum(v * g[k] for k, v in row.items()) for row in block)
        }

    assert all(not missing(g) for g in archive)
    assert missing(values(lambda x: sum(a * b for a, b in zip(x, x[2:])))) == {
        "geometry"
    }
    assert missing(values(lambda x: x[0])) == {"position"}
    assert missing(values(lambda x: sum(a * a * b for a, b in zip(x, x[1:])))) == {
        "response"
    }
    print(
        "81 records, rank 4, independent constraints:",
        {k: len(v) for k, v in blocks.items()},
    )
    print("Lag two, first entry, and oriented cubic each fail only the intended test")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    main()
