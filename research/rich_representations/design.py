"""FordA support, basis and code comparisons. See PLAN.md."""

import argparse
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "pooled_signatures" / "reclocking")
)
from compare_rocket import code_basis, dilated, ford  # noqa: E402

ALPHAS = np.logspace(-3, 3, 10)


def extra(x):
    u = np.diff(x, axis=1)
    result = {}
    for d in range(1, 9):
        for b in (d, 2 * d):
            end = u.shape[1] - 3 * d
            triple = (0, b, 3 * d)
            views = [u[:, j : j + end] for j in triple]
            value = views[0] * views[1] * views[2]
            result[triple] = value.sum(1) / (u.shape[1] + 2)
            for j, v in zip(triple, views):
                result[tuple(sorted((*triple, j)))] = (value * v).sum(1) / (
                    u.shape[1] + 2
                )
    return result


def hermite(keys, rms):
    """Raw moment columns to products of He_k(u/rms) - He_k(0)."""
    coeff = {1: {1: 1}, 2: {2: 1}, 3: {3: 1, 1: -3}, 4: {4: 1, 2: -6}}
    idx = {k: i for i, k in enumerate(keys)}
    t = np.zeros((len(idx), len(idx)))
    for key, i in idx.items():
        powers = Counter(key)
        for orders in product(*(coeff[p] for p in powers.values())):
            lower = tuple(
                lag for lag, count in zip(powers, orders) for _ in range(count)
            )
            t[idx[lower], i] = np.prod(
                [coeff[p][q] for p, q in zip(powers.values(), orders)]
            ) / rms ** len(lower)
    return t


def subsets(y):
    for seed in range(4319, 4324):
        rng = np.random.default_rng(seed)
        parts = [rng.permutation(np.flatnonzero(y == c)) for c in (-1, 1)]
        for n in (64, 256, 1024):
            neg = round(n * len(parts[0]) / len(y))
            yield seed, np.r_[parts[0][:neg], parts[1][: n - neg]]
    yield None, np.arange(len(y))


def archive(x):
    """Pool once, before selecting a code, scale subset or training examples."""
    return dilated(x), extra(x), x.shape[1] - 1


def run(path):
    x, y = ford.data(path)
    full, add, n = archive(x)
    del x
    return evaluate(full, add, n, y)


def evaluate(full, add, n, y):
    """Read only the archive, the increment count and the downstream labels."""
    pair = [k for k in full if len(set(k)) <= 2]
    remove = [k for k in full if len(set(k)) == 3 and max(k) > 32]
    assert (
        len(full) == 420
        and len(pair) == 292
        and len(add) == len(remove) == 64
        and not (full.keys() & add.keys())
    )
    bank = np.column_stack(list(full.values()))
    plus = np.column_stack(list(add.values()))
    keep = [k not in remove for k in full]
    test = np.arange(ford.N, len(y))
    rows = []
    for seed, tr in subsets(y[: ford.N]):
        rows.append(dict(seed=seed, n=len(tr), scores={}))

        def standard(z):
            return StandardScaler().fit(z[tr]).transform(z)

        def fit(name, z, reference=None):
            model = RidgeClassifierCV(alphas=ALPHAS).fit(z[tr], y[tr])
            score = model.decision_function(z[test])
            ok = np.where(score > 0, 1, -1) == y[test]
            rows[-1]["scores"][name] = dict(
                width=z.shape[1],
                alpha=float(model.alpha_),
                correct=int(ok.sum()),
                only_here=int((ok & ~reference).sum()) if reference is not None else 0,
                only_equal=int((reference & ~ok).sum()) if reference is not None else 0,
            )
            return ok, score

        scaler = StandardScaler().fit(bank[tr])
        z = scaler.transform(bank)
        ref, base = fit("equal", z)
        more = standard(plus)
        fit("pairs", z[:, [k in pair for k in full]], ref)
        fit("exchange", np.column_stack([z[:, keep], more]), ref)
        fit("union", np.column_stack([z, more]), ref)
        b = code_basis(full, scaler.scale_, [5])
        assert len(b) == 372
        core = z @ b.T
        fit("pascal", core, ref)
        fit("soft", 0.25 * z + 0.75 * core @ b, ref)
        # The stored sum of squared increments uses denominator n+2.
        rms = np.sqrt(np.mean(full[(0, 0)][tr]) * ((n + 2) / n))
        t = hermite(full, rms)
        h = bank @ t
        fit("hermite", standard(h), ref)
        if seed is None:
            restored = scaler.transform(np.linalg.solve(t.T, h.T).T)
            _, scores = fit("transport", restored, ref)
            rows[-1]["max_transport_error"] = float(np.max(np.abs(scores - base)))
            np.testing.assert_allclose(scores, base, atol=1e-8, rtol=1e-8)
        print(
            seed,
            len(tr),
            {k: v["correct"] for k, v in rows[-1]["scores"].items()},
            file=sys.stderr,
            flush=True,
        )
    return dict(
        test=len(test), numpy=np.__version__, sklearn=sklearn.__version__, runs=rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forda", type=Path)
    print(json.dumps(run(parser.parse_args().forda), indent=2, allow_nan=False))
