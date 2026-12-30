"""Linear recovery of specified mechanisms over the uniform binary cube."""

import json
from itertools import combinations_with_replacement, product

import numpy as np

from design import extra, hermite
from compare_rocket import dilated

N = 12
EQUAL = [(d, d) for d in (1, 2, 3)]
SKEW = [(1, 2), (2, 1)]


def keys(shapes):
    return sorted(
        {
            k
            for a, b in shapes
            for m in range(1, 5)
            for k in combinations_with_replacement((0, a, a + b), m)
            if k[0] == 0
        }
    )


def column(u, k):
    end = u.shape[1] - k[-1]
    return np.prod([u[:, lag : lag + end] for lag in k], axis=0).sum(1)


def bank(u, shapes):
    return np.column_stack([column(u, k) for k in keys(shapes)])


def verify():
    u = np.array([[1, 1, 0, 1], [1, 0, 1, 1]])
    for d in range(1, 8):
        x = np.pad(u, ((0, 0), (2 * d, 2 * d)))
        triples = [sorted(zip(row, row[d:], row[2 * d :])) for row in x]
        assert triples[0] == triples[1]
    assert column(u, (0, 1, 3)).tolist() == [1, 0]
    # Independent direct check on nonbinary data of all pilot columns and basis.
    u = np.random.default_rng(519).integers(-3, 4, (12, 83))
    x = np.pad(np.cumsum(u, axis=1), ((0, 0), (1, 0)))
    raw = dilated(x)
    joined = raw | extra(x)
    assert set(joined) == set(
        keys(
            [(d, d) for d in range(1, 33)]
            + [(a * d, b * d) for d in range(1, 9) for a, b in SKEW]
        )
    )
    for k, v in joined.items():
        np.testing.assert_allclose(v, column(u, k) / 85)
    coeff = hermite(raw, 2.0)
    rows = []
    for k in raw:
        value = 1
        for j in set(k):
            a = u[:, j : j + 83 - k[-1]] / 2
            value = value * (a, a * a, a**3 - 3 * a, a**4 - 6 * a * a)[k.count(j) - 1]
        rows.append(value.sum(1) / 85)
    np.testing.assert_allclose(
        np.column_stack(list(raw.values())) @ coeff, np.column_stack(rows), atol=1e-12
    )


def capacity(z, y):
    z = z.astype(float) - z.mean(0, dtype=float)
    norm = np.linalg.norm(z, axis=0)
    nz = norm > 0
    q, s, _ = np.linalg.svd(z[:, nz] / norm[nz], full_matrices=False)
    keep = s > 1e-10 * s[0]
    assert np.all(s[keep] > 1e-8 * s[0]) and np.all(s[~keep] < 1e-12 * s[0])
    c = np.square(q[:, keep].T @ y).sum(0)
    assert c.sum() <= keep.sum() + 1e-9
    return {
        "width": z.shape[1],
        "centered_rank": int(keep.sum()),
        "capacity": c.tolist(),
    }


def population():
    u = np.array(list(product((-1, 1), repeat=N)))
    probes = dict(
        lag2=column(u, (0, 2)),
        equal=column(u, (0, 2, 4)),
        skew=column(u, (0, 1, 3)) - column(u, (0, 2, 3)),
        lag7=column(u, (0, 7)),
        phase=u[:, 0] - u[:, -1],
        four=column(u, (0, 1, 2, 3)),
    )
    y = np.column_stack(list(probes.values()))
    assert not y.sum(0).any()
    y = y / np.linalg.norm(y, axis=0)
    np.testing.assert_allclose(y.T @ y, np.eye(len(probes)), atol=1e-12)
    return u, probes, y


def run():
    verify()
    u, probes, y = population()
    result = {}
    # Compare the base, a single target, all shared contrasts and both reports.
    base = bank(u, EQUAL)
    contrast = []
    for k in keys([SKEW[0]]):
        if len(set(k)) == 3:
            mirrored = tuple(2 if j == 1 else j for j in k)
            contrast.append(column(u, k) - column(u, mirrored))
    assert len(contrast) == 4
    ysum = column(u, (0, 1, 3)) + column(u, (0, 2, 3))
    ysum = ysum / np.linalg.norm(ysum)
    # Isolate the part of the quartic contrast unavailable from the base.
    q = column(u, (0, 0, 1, 3)) - column(u, (0, 0, 2, 3))
    centered = base - base.mean(0)
    r = q - centered @ np.linalg.lstsq(centered, q, rcond=1e-10)[0]
    assert np.linalg.norm(r) > 1 and np.isclose(r.mean(), 0)
    targets = np.column_stack([y, ysum, r / np.linalg.norm(r)])
    np.testing.assert_allclose(targets.T @ targets, np.eye(8), atol=1e-12)
    for name, z in [
        ("equal", base),
        ("cubic", np.column_stack([base, probes["skew"]])),
        ("contrast", np.column_stack([base, *contrast])),
        ("union", bank(u, EQUAL + SKEW)),
    ]:
        info = capacity(z, targets)
        np.testing.assert_allclose(
            info["capacity"],
            [
                1,
                1,
                int(name != "equal"),
                0,
                1,
                0,
                int(name == "union"),
                int(name in ("contrast", "union")),
            ],
            atol=1e-10,
        )
        result[name] = info
    return dict(length=N, probes=[*probes, "sum", "quartic_residual"], results=result)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
