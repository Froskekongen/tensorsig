"""Exploratory FordA comparison. See rocket.md for protocol and replay."""

import argparse
import json
import sys
from pathlib import Path

import aeon
import numba
import numpy as np
import sklearn
from aeon.transformations.collection.convolution_based import MiniRocket, Rocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

from study import ford, maps, pool


def dilated(x, max_gap=32):
    """Deduplicate translated monomials using a common denominator per trace."""
    d = np.diff(x, axis=1)
    n = d.shape[1]
    assert 2 * max_gap < n
    columns = {}
    for gap in range(1, max_gap + 1):
        for m in range(1, 5):
            for a, b, c in ford.powers(m):
                if not a:
                    continue
                key = (0,) * a + (gap,) * b + (2 * gap,) * c
                if key not in columns:
                    stop = n - key[-1]
                    prod = d[:, :stop].copy()
                    for k in key[1:]:
                        prod *= d[:, k : k + stop]
                    columns[key] = prod.sum(1) / (n + 2)
    return columns


def code_basis(features, scale, clocks):
    """Return orthonormal rows in standardized moment coordinates."""
    where = {key: j for j, key in enumerate(features)}
    rows = []
    for m in range(1, 5):
        weights, _, _, tables = maps(m)
        keys = [(a, b, c) for a, b, c in ford.powers(m) if a]
        for gap in range(1, 33):
            idx = [where[(0,) * a + (gap,) * b + (2 * gap,) * c] for a, b, c in keys]
            for clock in clocks:
                block = np.zeros((2**m, len(features)))
                block[:, idx] = tables[clock] * weights
                rows.append(block)
    mat = np.vstack(rows) * scale
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    keep = s > 1e-10
    assert s[keep].min() > 1e-8 and np.all(s[~keep] < 1e-12)
    return vt[keep]


def main(path, matched):
    x, y = ford.data(path)
    n = ford.N
    results = {}
    decisions = {}

    def evaluate(name, z, basis=None):
        scaler = StandardScaler().fit(z[:n])
        if basis is not None:
            z = scaler.transform(z) @ basis.T
            scaler = StandardScaler(with_std=False).fit(z[:n])
        model = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        model.fit(scaler.transform(z[:n]), y[:n])
        ok = model.predict(scaler.transform(z[n:])) == y[n:]
        decisions[name] = ok
        results[name] = dict(
            width=z.shape[1],
            alpha=float(model.alpha_),
            correct=int(ok.sum()),
            accuracy=float(ok.mean()),
        )
        print(name, results[name], file=sys.stderr, flush=True)

    bank, _ = pool(x)
    evaluate("adjacent", bank)
    evaluate("raw_lags_20", ford.lags(x, 20))
    features = dilated(x)
    full = np.column_stack(list(features.values()))
    np.testing.assert_allclose(bank, full[:, :20], atol=1e-13, rtol=1e-12)
    assert full.shape[1] == 420
    evaluate("dilated_degree_2", full[:, [len(k) <= 2 for k in features]])
    evaluate("dilated_degree_4", full)
    series = x[:, None, :].astype(np.float32)
    if matched:
        scale = StandardScaler().fit(full[:n]).scale_
        pascal = code_basis(features, scale, [5])
        joint = code_basis(features, scale, [5, 8])
        assert len(joint) == full.shape[1]
        evaluate("dilated_pascal", full, pascal)
        evaluate("two_codes", full, joint)
        assert np.array_equal(decisions["two_codes"], decisions["dilated_degree_4"])
        settings = [(MiniRocket, 420), (Rocket, 210)]
        seeds = range(ford.SEED, ford.SEED + 5)
        reference = "dilated_degree_4"
    else:
        settings = [
            (MiniRocket, 84),
            (MiniRocket, 10000),
            (Rocket, 10),
            (Rocket, 10000),
        ]
        seeds = [ford.SEED]
        reference = "MiniRocket_10000"
    for cls, count in settings:
        for seed in seeds:
            extractor = cls(n_kernels=count, n_jobs=4, random_state=seed)
            extractor.fit(series[:n])
            name = f"{cls.__name__}_{count}"
            if matched:
                name += f"_seed{seed}"
            z = extractor.transform(series)
            if matched:
                assert z.shape[1] == full.shape[1]
            evaluate(name, z)
            del z

    for name, ok in decisions.items():
        ref = decisions[reference]
        results[name].update(
            only_this=int((ok & ~ref).sum()), only_reference=int((~ok & ref).sum())
        )
    return dict(
        train=n,
        test=len(y) - n,
        seeds=list(seeds),
        reference=reference,
        versions={p.__name__: p.__version__ for p in (aeon, np, sklearn, numba)},
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forda", type=Path)
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    print(json.dumps(main(args.forda, args.matched), indent=2, allow_nan=False))
