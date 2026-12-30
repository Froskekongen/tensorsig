"""Train on the archive alone. See PLAN.md for the exploratory protocol."""

import argparse
import hashlib
import io
import json
import sys
from itertools import product
from math import factorial
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "forda"))
import run as ford  # noqa: E402

HYDRAULIC = {
    "PS1.txt": "168e2e663bb511043a15a9c978b93a6e0280b27b113133d0a26f738170af39c0",
    "profile.txt": "867987ca884b2f0fd607ad3918329eba887d095af2befa21122cea518eaa584a",
}
TASKS = ("cooler", "valve", "pump", "accumulator")
LEVELS = range(1, 5)
CLOCKS = (5, 1, 2, 3, 4, 6, 7, 8, 9)  # tenths, midpoint wins ties
PENALTIES = 10.0 ** -np.arange(13)


def read(z, name):
    raw = z.read(name)
    assert hashlib.sha256(raw).hexdigest() == HYDRAULIC[name]
    return np.loadtxt(io.BytesIO(raw))


def anchored(key):
    i = next(j for j, power in enumerate(key) if power)
    return key[i:] + (0,) * i


def pool(x):
    """One row per record. Compute direct filter outputs solely for verification."""
    keys = [k for m in LEVELS for k in ford.powers(m) if k[0]]
    bank = np.empty((len(x), len(keys)))
    check = np.empty(len(x))
    for start in range(0, len(x), 64):
        sl = slice(start, start + 64)
        d = np.pad(np.diff(x[sl], axis=1), ((0, 0), (2, 2)))
        a, b, c = d[:, :-2], d[:, 1:-1], d[:, 2:]
        prev = {(0, 0, 0): 1}
        for col, k in enumerate(keys):
            j = max(i for i in range(3) if k[i])
            parent = tuple(v - (i == j) for i, v in enumerate(k))
            term = prev[parent] * (a, b, c)[j]
            if sum(k) < 4:
                prev[k] = term
            bank[sl, col] = term.mean(axis=1)
        check[sl] = ((a - 0.5 * b - c) ** 3).mean(axis=1)
    return bank, check


def maps(m):
    """Expand the translated sums into the symmetric tensor metric."""
    keys = ford.powers(m)
    cols = [k for k in keys if k[0]]
    lift = np.zeros((len(keys), len(cols)))
    for j, key in enumerate(keys):
        lift[j, cols.index(anchored(key))] = np.sqrt(factorial(m) / ford.fac(key))
    scale = np.linalg.norm(lift, axis=0)
    ortho = lift / scale
    multiplicities = lift.sum(axis=1)  # square roots of the multinomials
    contraction = multiplicities @ ortho
    query = (
        multiplicities * np.array([(-0.5) ** b * (-1) ** c for a, b, c in keys]) @ ortho
    )
    matrices = {}
    for clock in CLOCKS:
        t = clock / 10
        # In the basis of the two endpoints the rows are e0, (1-t,t), e1.
        w = np.zeros((2**m, len(keys)))
        for i, word in enumerate(product((0, 1), repeat=m)):
            for j, (a, b, c) in enumerate(keys):
                if not any(word[:a]) and all(word[a + b :]):
                    r = sum(word[a : a + b])
                    w[i, j] = (
                        t**r
                        * (1 - t) ** (b - r)
                        / np.sqrt(factorial(m) * ford.fac(keys[j]))
                    )
        matrices[clock] = w @ ortho
    return scale, contraction, query, matrices


def verify_chen(x, levels):
    """Independent multiplication for the first recording, all 9 clocks."""
    d = np.pad(np.diff(x), 2)
    triples = np.lib.stride_tricks.sliding_window_view(d, 3)
    for clock in CLOCKS:
        t = clock / 10
        rows = np.array([[1, 0], [1 - t, t], [0, 1]])
        unit = np.ones((len(triples), 1))
        sig = [unit] + [np.zeros((len(triples), 2**m)) for m in LEVELS]

        def times(a, b):
            return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)

        for col, row in zip(triples.T, rows):
            segment = [unit]
            for m in LEVELS:
                segment.append(times(segment[-1], col[:, None] * row) / m)
            for m in reversed(LEVELS):
                sig[m] += sum(times(sig[m - k], segment[k]) for k in range(1, m + 1))
        for m, (z, _, h) in zip(LEVELS, levels):
            np.testing.assert_allclose(
                sig[m].mean(axis=0), h[clock] @ z[0], atol=1e-10, rtol=1e-10
            )


def decode(bank):
    levels, models = [], {}
    offset = 0
    for m in LEVELS:
        scale, ordinary, query, h = maps(m)
        z = bank[:, offset : offset + len(scale)] * scale
        levels.append((z, ordinary, h))
        if m == 3:
            target = z @ query
        for clock in CLOCKS:
            _, s, v = np.linalg.svd(h[clock], full_matrices=True)
            rank = int((s > 1e-11).sum())
            assert rank == len(scale) - max(0, m - 2)
            models.setdefault(clock, []).append(v[:rank].T)
            if clock == 5:
                models.setdefault("missing", []).append(v[rank:].T)
        models.setdefault("ordinary", []).append(
            ordinary[:, None] / np.linalg.norm(ordinary)
        )
        models.setdefault("bank", []).append(np.eye(len(scale)))
        offset += len(scale)
    assert offset == bank.shape[1] == 20
    return levels, models, target


def designs(levels, raw, models, train, w):
    def center(x):
        return x - np.average(x[train], axis=0, weights=w[train])

    def rms(x):
        return np.sqrt(np.average(np.square(x[train]).sum(1), weights=w[train]))

    centered = [center(z) / rms(center(z @ h[:, None])) for z, h, _ in levels]
    matrices = {
        k: np.hstack([z @ p for z, p in zip(centered, basis)])
        for k, basis in models.items()
    }
    matrices["raw"] = center(raw) / rms(center(raw))
    return matrices, centered


def fit(x, y, w, tr, te, penalties, erased=None):
    weight = w[tr] / w[tr].sum()
    mu = weight @ y[tr]
    root = np.sqrt(weight[:, None])
    u, s, vt = np.linalg.svd(root * x[tr], full_matrices=False)
    coeff = u.T @ (root * (y[tr] - mu))
    path = s[:, None] / (s[:, None] ** 2 + penalties)
    beta = vt.T @ (coeff[:, :, None] * path[:, None, :]).reshape(len(s), -1)

    def predict(design):
        scores = (design[te] @ beta).reshape(len(te), y.shape[1], -1)
        return (scores + mu[:, None]).argmax(axis=1)

    return predict(x), None if erased is None else predict(erased)


def experiment(labels, raw, bank, outer, w):
    levels, models, target = decode(bank)
    _, y = np.unique(labels, return_inverse=True)
    onehot = np.eye(y.max() + 1)[y]
    results, all_loss, all_err = [], [], []
    valid = np.zeros(len(y), bool)
    correct = {}
    for tr, te, folds in outer:
        assert not valid[te].any()
        valid[te] = True
        scores = {}
        for a, b in folds:
            assert set(a).isdisjoint(b) and set(a).union(b) == set(tr)
            inputs, _ = designs(levels, raw, models, a, w)
            for name, x in inputs.items():
                pred, _ = fit(x, onehot, w, a, b, PENALTIES)
                scores[name] = scores.get(name, 0) + w[b] @ (pred == y[b, None])
        best = max(CLOCKS, key=lambda k: round(scores[k].max(), 8))
        inputs, centered = designs(levels, raw, models, tr, w)
        erased = np.hstack(
            [z @ q @ (q.T @ p) for z, q, p in zip(centered, models[5], models[best])]
        )
        inputs["refit"] = erased
        selections = {
            "ordinary": "ordinary",
            "midpoint": 5,
            "selected": best,
            "bank": "bank",
            "missing": "missing",
            "raw": "raw",
            "refit": "refit",
        }
        major = (w[tr] @ onehot[tr]).round(8).argmax()
        pred, penalties = {"constant": np.full(len(te), major)}, {}
        for name, model in selections.items():
            source = best if model == "refit" else model
            penalty = PENALTIES[scores[source].round(8).argmax()]
            penalties[name] = float(penalty)
            out, drop = fit(
                inputs[model],
                onehot,
                w,
                tr,
                te,
                np.array([penalty]),
                erased if name == "selected" else None,
            )
            pred[name] = out[:, 0]
            if drop is not None:
                pred["frozen"] = drop[:, 0]
        if best == 5:
            assert np.array_equal(pred["selected"], pred["midpoint"])
            assert np.array_equal(pred["refit"], pred["midpoint"])
        for k, p in pred.items():
            correct.setdefault(k, np.zeros(len(y), bool))[te] = p == y[te]
        z = inputs[5]
        mu = np.average(target[tr], weights=w[tr])
        root = np.sqrt(w[tr])
        beta = np.linalg.lstsq(
            z[tr] * root[:, None], (target[tr] - mu) * root, rcond=None
        )[0]
        base = target[te] - mu
        all_err.append(w[te] @ (base - z[te] @ beta) ** 2)
        all_loss.append(w[te] @ base**2)
        results.append(
            dict(
                train=len(tr),
                test=len(te),
                theta=best / 10,
                penalties=penalties,
                validation={
                    str(k): float(scores[k].max() / w[tr].sum()) for k in CLOCKS
                },
                accuracy={
                    k: float(np.average(v[te], weights=w[te]))
                    for k, v in correct.items()
                },
            )
        )

    def total(mask):
        return float(w[valid] @ mask[valid])

    paired = {
        k: dict(
            selected_only=total(correct["selected"] & ~v),
            other_only=total(~correct["selected"] & v),
        )
        for k, v in correct.items()
    }
    return dict(
        test_weight=float(w[valid].sum()),
        outer=results,
        paired=paired,
        accuracy={k: total(v) / w[valid].sum() for k, v in correct.items()},
        filter_relative_rmse=float(np.sqrt(sum(all_err) / sum(all_loss))),
    )


def study(hydraulic, forda):
    report = {}
    with ZipFile(hydraulic) as z:
        x = read(z, "PS1.txt")
        assert x.shape == (2205, 6000)
        bank, direct = pool(x)
        raw = x.reshape(len(x), 20, -1).mean(axis=2)
        profile = read(z, "profile.txt")[:, :4]
    for dataset in ("hydraulic", "balanced_sensitivity", "FordA"):
        if dataset != "FordA":
            _, g, counts = np.unique(
                profile, axis=0, return_inverse=True, return_counts=True
            )
            assert len(counts) == 144
            if dataset == "hydraulic":
                f = (np.random.default_rng(4319).permutation(len(counts)) % 5)[g]
            else:
                # Post hoc. Two four-level factors guarantee balanced marginals.
                f = sum(np.unique(col, return_inverse=True)[1] for col in profile.T) % 4
                for col in profile.T:
                    for v in np.unique(col):
                        assert (
                            np.ptp(
                                np.bincount(
                                    f[col == v], weights=1 / counts[g[col == v]]
                                )
                            )
                            < 1e-10
                        )
            w = 1 / counts[g]
            outer = []
            for j in range(int(f.max()) + 1):
                tr, te = np.flatnonzero(f != j), np.flatnonzero(f == j)
                assert set(g[tr]).isdisjoint(g[te])
                inner = [
                    (tr[f[tr] != k], tr[f[tr] == k])
                    for k in range(int(f.max()) + 1)
                    if k != j
                ]
                outer.append((tr, te, inner))
            tasks = dict(zip(TASKS, profile.T))
        else:
            x, y = ford.data(forda)
            bank, direct = pool(x)
            raw = ford.lags(x, 20)
            outer = [(np.arange(ford.N), np.arange(ford.N, len(y)), ford.folds(y))]
            w = np.ones(len(y))
            tasks = {"symptom": y}
        levels, _, target = decode(bank)
        verify_chen(x[0], levels)
        diff = np.linalg.norm(target - direct) / np.linalg.norm(direct)
        assert diff < 1e-11
        if dataset != "hydraulic":
            del x
        report[dataset] = dict(
            filter_replay_relative_l2=float(diff),
            tasks={k: experiment(v, raw, bank, outer, w) for k, v in tasks.items()},
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hydraulic", type=Path)
    parser.add_argument("forda", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.hydraulic, args.forda), indent=2, allow_nan=False))
