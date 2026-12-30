"""Fixed recurrent features vs pooled moments on FordA. See reservoir.md."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "pooled_signatures" / "reclocking")
)
from compare_rocket import dilated, ford  # noqa: E402


WIDTH = 420
RHO = 0.95
SEEDS = [4319, 4320, 4321]
NAMES = [
    "last",
    "mean",
    "mean_square",
    "mean_and_square",
    "all_means_and_squares",
    "pooled_plus_moments",
]


def network(seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(WIDTH, WIDTH)))
    w = (RHO * q * np.sign(r.diagonal())).astype(np.float32)
    u = rng.uniform(-0.5, 0.5, size=WIDTH).astype(np.float32)
    b = rng.uniform(-0.2, 0.2, size=WIDTH).astype(np.float32)
    wd = w.astype(float)
    # Bound the operator norm discrepancy of the rounded matrix using Frobenius.
    assert np.linalg.norm(wd.T @ wd - RHO**2 * np.eye(WIDTH)) < 1e-5
    return w, u, b


def states(x, w, u, b):
    last = np.empty((len(x), WIDTH), dtype=np.float32)
    mean = np.empty_like(last, dtype=float)
    square = np.empty_like(mean)
    for start in range(0, len(x), 512):
        sl = slice(start, start + 512)
        block = np.ascontiguousarray(x[sl].T, dtype=np.float32)
        h = np.zeros_like(last[sl])
        total = np.zeros_like(h, dtype=float)
        energy = np.zeros_like(total)
        drive = np.empty_like(h)
        for sample in block:
            np.multiply(sample[:, None], u, out=drive)
            drive += b
            h = h @ w
            h += drive
            np.tanh(h, out=h)
            total += h
            energy += h * h
        last[sl] = h
        mean[sl] = total / len(block)
        square[sl] = energy / len(block)
    return last.astype(float), mean, square


def verify(x, params, outputs):
    """Compare with independent double precision, one trace at a time."""
    w, u, b = [v.astype(float) for v in params]
    worst = 0.0
    for i in [0, 511, 512, ford.N, len(x) - 1]:
        history = np.zeros((x.shape[1] + 1, WIDTH))
        for t, value in enumerate(x[i]):
            history[t + 1] = np.tanh(w.T @ history[t] + u * value + b)
        v = history[1:]
        for field, ref in zip(outputs, [v[-1], v.mean(0), (v**2).mean(0)], strict=True):
            worst = max(worst, float(np.abs(field[i] - ref).max()))
    assert worst < 1e-5
    return worst


def score(z, y):
    assert z.shape[0] == len(y) and np.isfinite(z).all()
    n = ford.N
    scaler = StandardScaler().fit(z[:n])
    model = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    model.fit(scaler.transform(z[:n]), y[:n])
    ok = model.predict(scaler.transform(z[n:])) == y[n:]
    return ok, dict(
        width=z.shape[1],
        alpha=float(model.alpha_),
        correct=int(ok.sum()),
        accuracy=float(ok.mean()),
    )


def run(path):
    x, y = ford.data(path)
    bank = np.column_stack(list(dilated(x).values()))
    assert bank.shape == (len(y), WIDTH)
    ref, moment = score(bank, y)
    results = []
    for seed in SEEDS:
        params = network(seed)
        outputs = states(x, *params)
        worst = verify(x, params, outputs)
        _, mean, square = outputs
        both = np.column_stack([m[:, : WIDTH // 2] for m in (mean, square)])
        metrics = {}
        for name, z in zip(
            NAMES,
            [
                *outputs,
                both,
                np.column_stack([mean, square]),
                np.column_stack([both, bank]),
            ],
            strict=True,
        ):
            ok, row = score(z, y)
            row.update(
                only_model=int((ok & ~ref).sum()), only_moments=int((~ok & ref).sum())
            )
            metrics[name] = row
        print(seed, metrics, file=sys.stderr, flush=True)
        results.append(dict(seed=seed, max_abs_check_error=worst, scores=metrics))
    summary = {}
    for name in NAMES:
        rates = [row["scores"][name]["accuracy"] for row in results]
        summary[name] = dict(
            mean=float(np.mean(rates)), low=min(rates), high=max(rates)
        )
    return dict(
        train=ford.N,
        test=len(ref),
        states=WIDTH,
        single_block_features=WIDTH,
        radius=RHO,
        versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
        moments=moment,
        average_over_seeds=summary,
        runs=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forda", type=Path)
    print(json.dumps(run(parser.parse_args().forda), indent=2, allow_nan=False))
