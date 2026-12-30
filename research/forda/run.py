"""Reproduce the scalar FordA pilot with NumPy and the original UEA zip."""

import hashlib
import io
import json
import sys
from functools import cache
from itertools import product
from math import factorial
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HASHES = {
    "TRAIN": "f6e183889d47f05a836e2e236163840ad74cb2e07ab03bf4239d033b69c11d0f",
    "TEST": "1bf5b9ed067efc4ecdef01f99854325af3308b19e05ad5e195dde538bb1489da",
}
N = 3601
DEPTH = 8
SEED = 4319


def data(path):
    frames = []
    with ZipFile(path) as z:
        for tag, digest in HASHES.items():
            raw = z.read(f"FordA_{tag}.txt")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unexpected {tag} file")
            frames.append(np.loadtxt(io.BytesIO(raw)))
    assert [x.shape for x in frames] == [(N, 501), (1320, 501)]
    x = np.vstack(frames)
    assert np.isfinite(x).all() and set(x[:, 0]) == {-1, 1}
    return x[:, 1:], x[:, 0]


def powers(m):
    return [(i, j - i, m - j) for i in range(m + 1) for j in range(i, m + 1)]


def fac(key):
    a, b, c = key
    return factorial(a) * factorial(b) * factorial(c)


def moments(d):
    """Divide by the factorials of the three exponents after averaging."""
    samples = np.empty((len(d), 165))
    for lo in range(0, len(d), 128):
        batch = d[lo : lo + 128]
        rows = (batch[:, :-2], batch[:, 1:-1], batch[:, 2:])
        prev = {(0, 0, 0): 1.0}
        col = 0
        for m in range(DEPTH + 1):
            now = {}
            for key in powers(m):
                if m == 0:
                    val = 1.0
                else:
                    axis = next(i for i, n in enumerate(key) if n)
                    parent = list(key)
                    parent[axis] -= 1
                    now[key] = prev[tuple(parent)] * rows[axis]
                    val = now[key].mean(axis=1) / fac(key)
                samples[lo : lo + len(batch), col] = val
                col += 1
            if m:
                prev = now
    return samples


@cache
def maps(m):
    """Two cuts split a binary word into three consecutive exponential factors."""
    keys = powers(m)
    lookup = {
        key: i for i, key in enumerate(k for n in range(m + 1) for k in powers(n))
    }
    coded = np.zeros((2**m, len(keys)))
    clock = np.zeros((2**m, len(lookup)))
    for i, word in enumerate(product((0, 1), repeat=m)):
        for j, k in enumerate(keys):
            a, b, _ = k
            pieces = (word[:a], word[a : a + b], word[a + b :])
            # A zero uses x in both lifts. A one uses i*x or the constant 1.
            if 1 not in pieces[0]:
                coded[i, j] = 2 ** sum(pieces[2])
            exps = tuple(w.count(0) for w in pieces)
            clock[i, lookup[exps]] += fac(exps) / fac(k)
    # With one physical channel the graph uses only its core words.
    mask = [0] + [
        int("0" * a + "1" + "0" * (b - 1) + "1" * c, 2) for a, b, c in keys if b
    ]
    keep = [j for j, (_, b, _) in enumerate(keys) if b != 1]
    q = np.linalg.qr(coded[:, keep], mode="reduced")[0]
    assert len(mask) == len(set(mask)) == q.shape[1]
    np.testing.assert_allclose(q @ (q.T @ coded), coded, atol=1e-10)
    return coded, clock, mask, q


def check_maps():
    """Compare both polynomial lifts with direct concatenation on three windows."""
    d = np.array([[1.25, 0, -0.75, 0.5, -1.0]])
    z = moments(d)[0]
    for clock in (False, True):
        totals = [np.zeros(2**m) for m in range(DEPTH + 1)]
        for triple in np.lib.stride_tricks.sliding_window_view(d[0], 3):
            sig = [np.ones(1)] + [np.zeros_like(v) for v in totals[1:]]
            for i, x in enumerate(triple):
                step = np.array([x, 1 if clock else i * x])
                exp = [np.ones(1)]
                for j in range(1, DEPTH + 1):
                    exp.append(np.kron(exp[-1], step) / j)
                sig = [
                    sum(np.kron(sig[m - j], exp[j]) for j in range(m + 1))
                    for m in range(DEPTH + 1)
                ]
            for s, total in zip(sig, totals, strict=True):
                total += s / 3
        start = 1
        for m in range(1, DEPTH + 1):
            h, t, _, _ = maps(m)
            stop = start + h.shape[1]
            got = t @ z[:stop] if clock else h @ z[start:stop]
            np.testing.assert_allclose(got, totals[m], atol=1e-12, rtol=1e-12)
            start = stop


def fp16(x):
    e = np.frexp(np.max(np.abs(x), axis=1, keepdims=True))[1]
    scale = np.exp2(e.astype(float) - 15)
    out = (x / scale).astype(np.float16).astype(float) * scale
    assert np.isfinite(out).all()
    return out


def relative(x, ref):
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def lags(x, count):
    return np.column_stack(
        [(x[:, k:] * x[:, : x.shape[1] - k]).mean(axis=1) for k in range(count)]
    )


def features(x):
    d = np.diff(x, axis=1)
    z = moments(d)
    blocks = {
        "coded": [],
        "graph64": [],
        "graph32": [],
        "graph16": [],
        "orthogonal16": [],
        "clock": [],
        "uncoded": [],
        "physical": [],
        "lag_differences": [lags(d, 3)],
        "lag_samples": [lags(x, 128)],
        "spectrum": [np.abs(np.fft.rfft(x, axis=1)[:, 1:]) ** 2],
    }
    checks = {}
    start = 1
    for m in range(1, DEPTH + 1):
        h, clock, mask, q = maps(m)
        stop = start + h.shape[1]
        physical = z[:, start:stop]
        full = physical @ h.T
        chart = physical @ h[mask].T
        restriction = q[mask]
        norms = np.linalg.norm(restriction, axis=1)
        decoder = np.linalg.inv(restriction.T)
        blocks["coded"].append(full)
        blocks["graph64"].append(chart @ decoder)
        blocks["graph32"].append(chart.astype(np.float32).astype(float) @ decoder)
        blocks["graph16"].append((fp16(chart / norms) * norms) @ decoder)
        blocks["orthogonal16"].append(fp16(full @ q))
        blocks["clock"].append(z[:, :stop] @ clock.T)
        blocks["uncoded"].append(full[:, :1])
        blocks["physical"].append(physical)
        t = slice(N, None)
        checks[m] = {
            "words": len(mask),
            "test_relative_tensor_error": {
                k: relative(blocks[k][-1][t] @ q.T, full[t])
                for k in ("graph64", "graph32", "graph16", "orthogonal16")
            },
        }
        assert checks[m]["test_relative_tensor_error"]["graph64"] < 1e-11
        if m == 2:
            a, b, c = d[:, :-2], d[:, 1:-1], d[:, 2:]
            area = (a * b + 2 * a * c + b * c).mean(axis=1) / 2
            np.testing.assert_allclose((full[:, 1] - full[:, 2]) / 2, area, atol=1e-12)
        start = stop
    for m in (2, 4, 6):
        blocks[f"coded_{m}"] = blocks["coded"][:m]
    return blocks, checks


def design(blocks, train, test):
    xs, vs, scales = [], [], []
    for block in blocks:
        mu = block[train].mean(axis=0)
        z = block[train] - mu
        scale = np.sqrt(np.square(z).sum() / len(train))
        xs.append(z / scale)
        vs.append((block[test] - mu) / scale)
        scales.append((mu, scale))
    return np.hstack(xs), np.hstack(vs), scales


def folds(y):
    rng = np.random.default_rng(SEED)
    indices = np.empty(N, dtype=int)
    for label in (-1, 1):
        idx = rng.permutation(np.flatnonzero(y[:N] == label))
        indices[idx] = np.arange(len(idx)) % 5
    return [
        (np.flatnonzero(indices != j), np.flatnonzero(indices == j)) for j in range(5)
    ]


def ridge(blocks, y, *, audit=False):
    penalties = 10.0 ** np.arange(2, -11, -1)
    by_fold = []
    for train, valid in folds(y):
        x, v, _ = design(blocks, train, valid)
        offset = y[train].mean()
        eig, vec = np.linalg.eigh(x.T @ x)
        b = vec.T @ (x.T @ (y[train] - offset))
        path = b[:, None] / (eig[:, None] + len(train) * penalties)
        scores = v @ (vec @ path) + offset
        by_fold.append(((scores >= 0) == (y[valid, None] > 0)).sum(axis=0))
    correct = np.sum(by_fold, axis=0)
    i = np.argmax(correct)
    x, v, scales = design(blocks, np.arange(N), np.arange(N, len(y)))
    offset = y[:N].mean()
    weights = np.linalg.solve(
        x.T @ x + N * penalties[i] * np.eye(x.shape[1]), x.T @ (y[:N] - offset)
    )
    summary = {
        "features": x.shape[1],
        "penalty": float(penalties[i]),
        "validation_correct": int(correct[i]),
    }
    if audit:
        # Cross-check the selected, weakly regularized solve independently.
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        coeff = s * (u.T @ (y[:N] - offset)) / (s**2 + N * penalties[i])
        svd_score = v @ (vt.T @ coeff) + offset
        direct_score = v @ weights + offset
        np.testing.assert_array_equal(svd_score >= 0, direct_score >= 0)
        summary["post_hoc"] = {
            "penalties": penalties.tolist(),
            "fold_sizes": [len(valid) for _, valid in folds(y)],
            "fold_correct": np.asarray(by_fold).tolist(),
            "best_by_fold": penalties[np.argmax(by_fold, axis=1)].tolist(),
            "best_omit_fold": penalties[
                np.argmax(correct - np.asarray(by_fold), axis=1)
            ].tolist(),
            "weight_norm": float(np.linalg.norm(weights)),
            "svd_relative_score_error": relative(svd_score, direct_score),
        }
    return summary, v @ weights + offset, (weights, offset, scales)


def fixed_score(blocks, model):
    """Apply the same dense head to QR coordinates without expanding any rows."""
    weights, offset, scales = model
    score = np.full(len(blocks[0]) - N, offset)
    for m, (features, (mu, scale)) in enumerate(zip(blocks, scales, strict=True), 1):
        q = maps(m)[-1]
        w, weights = weights[: 2**m], weights[2**m :]
        score += (features[N:] @ (q.T @ w) - mu @ w) / scale
    assert not len(weights)
    return score


def main(path):
    check_maps()
    x, y = data(path)
    blocks, checks = features(x)
    result = {
        "hashes": HASHES,
        "numpy": np.__version__,
        "protocol_sha256": hashlib.sha256(
            Path(__file__).with_name("protocol.md").read_bytes()
        ).hexdigest(),
        "train": N,
        "test": len(x) - N,
        "levels": checks,
        "models": {},
    }
    summary, ref, model = ridge(blocks["coded"], y, audit=True)
    truth = y[N:] > 0
    good = (ref >= 0) == truth
    start = 0
    for m in range(1, DEPTH + 1):
        mixed = blocks["graph64"].copy()
        mixed[m - 1] = blocks["graph16"][m - 1]
        one = fixed_score(mixed, model)
        checks[m]["post_hoc_graph16_only_this_degree"] = {
            "standardized_weight_norm": float(
                np.linalg.norm(model[0][start : start + 2**m])
            ),
            "relative_score_error": relative(one, ref),
            "decision_flips": int(((one >= 0) != (ref >= 0)).sum()),
        }
        start += 2**m
    for key, xs in blocks.items():
        if key == "coded":
            info, scores = summary, ref
        elif key in ("graph32", "orthogonal16"):
            info, scores = {}, None
        else:
            info, scores, _ = ridge(xs, y, audit=key in ("graph64", "graph16"))
        if scores is not None:
            ok = (scores >= 0) == truth
            info.update(
                correct=int(ok.sum()),
                accuracy=float(ok.mean()),
                coded_only=int((good & ~ok).sum()),
                other_only=int((ok & ~good).sum()),
            )
        if key.startswith(("graph", "orthogonal")):
            fixed = fixed_score(xs, model)
            info["fixed_head"] = {
                "relative_score_error": relative(fixed, ref),
                "max_abs_score_error": float(np.max(np.abs(fixed - ref))),
                "decision_flips": int(((fixed >= 0) != (ref >= 0)).sum()),
                "correct": int(((fixed >= 0) == truth).sum()),
            }
            if key == "graph64":
                assert relative(fixed, ref) < 1e-9
                info["refit_relative_score_error"] = relative(scores, ref)
        result["models"][key] = info
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
