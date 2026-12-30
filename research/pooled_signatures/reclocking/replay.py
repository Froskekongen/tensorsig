"""Post hoc numerical controls. Reuse the same label-free archives as study.py."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import study


def kernel(m, t):
    """Interior kernel vectors in the metric used by study.py."""
    keys = [k for k in study.ford.powers(m) if k[0]]
    scale = study.maps(m)[0]
    k = np.zeros((len(keys), max(m - 2, 0)))
    for i in range(1, m - 1):
        for power, value in [
            ((i, 1, m - 1 - i), 1),
            ((i + 1, 0, m - 1 - i), t - 1),
            ((i, 0, m - i), -t),
        ]:
            k[keys.index(power), i - 1] = study.ford.fac(power) * value
    return scale[:, None] * k


def extra(m, t, derivative=False):
    """Words 0^j 1^(m-j) for rows (1,0),(1,t),(1,1), or their derivatives."""
    scale = study.maps(m)[0]
    keys = [k for k in study.ford.powers(m) if k[0]]
    rows = np.zeros((max(m - 2, 0), len(keys)))
    for j in range(1, m - 1):
        for key in study.ford.powers(m):
            a, b, _ = key
            if a <= j:
                r = max(0, a + b - j)
                val = r * t ** (r - 1) if derivative else t**r
                rows[j - 1, keys.index(study.anchored(key))] += val / study.ford.fac(
                    key
                )
    return rows / scale


def precision(levels, models):
    result = {}
    for method in ["moments", "complement", "derivative", 2.0**-2, 2.0**-8, 2.0**-16]:
        errors, condition = [], []
        for m, (z, _, _) in zip(study.LEVELS, levels):
            first = models[5][m - 1].T
            if method == "moments":
                enc = np.eye(z.shape[1])
            else:
                if method == "complement":
                    rows = models["missing"][m - 1].T
                else:
                    tangent = method == "derivative"
                    t = 0.5 if tangent else 0.5 + method
                    rows = extra(m, t, tangent)
                    expected = np.eye(len(rows)) * (1 if tangent else method)
                    np.testing.assert_allclose(
                        rows @ kernel(m, 0.5), expected, atol=1e-13
                    )
                enc = np.vstack((first, rows))
            stored = (z @ enc.T).astype(np.float32)
            recovered = np.linalg.solve(enc, stored.T.astype(float)).T
            errors.append(float(np.linalg.norm(recovered - z) / np.linalg.norm(z)))
            condition.append(float(np.linalg.cond(enc)))
            if m == 3:
                h = study.maps(m)[2]
                query_error = float(
                    np.linalg.norm((recovered - z) @ h) / np.linalg.norm(z @ h)
                )
        result[str(method)] = dict(
            condition=condition, moment_error=errors, cubic_relative_l2=query_error
        )
    return result


def clock_path(levels, models, raw, labels, w, train, test):
    """Solve at fixed lambda by three constraints and by a separate SVD."""
    data, _ = study.designs(levels, raw, models, train, w)
    _, cls = np.unique(labels, return_inverse=True)
    y = np.eye(cls.max() + 1)[cls]
    weight = w[train] / w[train].sum()
    root = np.sqrt(weight[:, None])
    x = data["bank"]
    a = root * x[train]
    b = root * (y[train] - weight @ y[train])
    penalty = 1e-6
    h = a.T @ a + penalty * np.eye(20)
    full = np.linalg.solve(h, a.T @ b)

    def columns(t):
        out = np.zeros((20, 3))
        out[4:10, :1] = kernel(3, t)
        out[10:, 1:] = kernel(4, t)
        return out

    k0, k1 = columns(0), columns(1)
    r0, r1 = [np.linalg.solve(h, k) for k in (k0, k1)]
    errors = []
    for c in study.CLOCKS:
        t = c / 10
        k = (1 - t) * k0 + t * k1
        r = (1 - t) * r0 + t * r1
        for m, (_, _, maps) in zip(study.LEVELS, levels):
            np.testing.assert_allclose(maps[c] @ kernel(m, t), 0, atol=1e-13)
        constrained = full - r @ np.linalg.solve(k.T @ r, k.T @ full)
        u, s, vt = np.linalg.svd(root * data[c][train], full_matrices=False)
        direct = data[c][test] @ vt.T @ ((s / (s * s + penalty))[:, None] * (u.T @ b))
        errors.append(float(np.max(np.abs(x[test] @ constrained - direct))))
    assert max(errors) < 1e-7
    return dict(penalty=penalty, max_abs_score_error=max(errors))


def check(x, labels, w, tr, te):
    bank, _ = study.pool(x)
    levels, models, _ = study.decode(bank)
    return dict(
        storage=precision(levels, models),
        ridge=clock_path(levels, models, bank, labels, w, tr, te),
    )


def run(hydraulic, forda):
    with ZipFile(hydraulic) as z:
        profile = study.read(z, "profile.txt")[:, :4]
        _, groups, sizes = np.unique(
            profile, axis=0, return_inverse=True, return_counts=True
        )
        f = (np.random.default_rng(4319).permutation(len(sizes)) % 5)[groups]
        hydraulic_result = check(
            study.read(z, "PS1.txt"),
            profile[:, 3],
            1 / sizes[groups],
            np.flatnonzero(f != 0),
            np.flatnonzero(f == 0),
        )
    x, labels = study.ford.data(forda)
    return dict(
        hydraulic=hydraulic_result,
        FordA=check(
            x,
            labels,
            np.ones(len(x)),
            np.arange(study.ford.N),
            np.arange(study.ford.N, len(x)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hydraulic", type=Path)
    parser.add_argument("forda", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.hydraulic, args.forda), indent=2, allow_nan=False))
