"""One official split per task. See PLAN.md for the predeclared comparisons."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import aeon
import numba
import numpy as np
import scipy
import sklearn
from aeon.datasets import load_from_ts_file
from aeon.transformations.collection.convolution_based import MiniRocket
from scipy.stats import binomtest
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

from panel_features import WIDTH, features

HERE = Path(__file__).parent
PREDICTIONS = {
    "BME": "Position",
    "UMD": "Excursion",
    "PowerCons": "Position",
    "FreezerRegularTrain": "Excursion",
    "BasicMotions": "Envelope",
    "Epilepsy": "Envelope",
    "RacketSports": "Orientation",
    "UWaveGestureLibrary": "Orientation",
}
SEEDS = range(4319, 4324)
ALPHAS = np.logspace(-3, 3, 10)


def load_data(root, task):
    path = root / (task + ".zip")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = {
        name: sha
        for sha, name in (
            s.split() for s in (HERE / "sha256.txt").read_text().splitlines()
        )
    }
    if digest != expected[path.name]:
        raise ValueError(f"Archive changed for {task}")
    frames = []
    with ZipFile(path) as z, TemporaryDirectory() as tmp:
        for split in ("TRAIN", "TEST"):
            ts = Path(tmp) / f"{task}_{split}.ts"
            ts.write_bytes(z.read(ts.name))
            x, y = load_from_ts_file(str(ts))
            if not isinstance(x, np.ndarray) or x.ndim != 3 or not np.isfinite(x).all():
                raise ValueError(f"Expected finite fixed-length data for {task}")
            frames.append((x, np.asarray(y)))
    (train, y), (test, truth) = frames
    return np.concatenate((train, test)).astype(float), y, truth


def score_features(z, y):
    n = len(y)
    scaler = StandardScaler()
    train = scaler.fit_transform(z[:n])
    model = RidgeClassifierCV(alphas=ALPHAS).fit(train, y)
    pred = model.predict(scaler.transform(z[n:]))
    meta = dict(
        width=z.shape[1],
        alpha=float(model.alpha_),
        varying=int(np.count_nonzero(scaler.var_ > 0)),
    )
    if z.shape[1] <= WIDTH:
        centered = train.astype(float)
        centered -= centered.mean(axis=0)
        meta["rank"] = int(np.linalg.matrix_rank(centered))
    return pred, meta


def fit_all(x, y):
    n = len(y)
    predictions = {}
    for key, matrix in features(x, n).items():
        predictions[key] = score_features(matrix, y)
    raw = x.astype(np.float32)
    for request in (WIDTH, 10000):
        for seed in SEEDS:
            model = MiniRocket(n_kernels=request, n_jobs=4, random_state=seed)
            model.fit(raw[:n])
            train = model.transform(raw[:n])
            test = model.transform(raw[n:])
            if train.shape[1] != request // 84 * 84:
                raise ValueError("Unexpected MiniRocket width")
            pred, meta = score_features(np.concatenate((train, test)), y)
            predictions[f"Mini{train.shape[1]}_{seed}"] = (pred, meta)
            del train, test, model
    return predictions


def pair(a, b):
    return [int((a & ~b).sum()), int((~a & b).sum())]


def measure(task, x, y, truth, outputs):
    target = PREDICTIONS[task]
    ok = {k: pred == truth for k, (pred, _) in outputs.items()}
    rows = {}
    for name, (pred, meta) in outputs.items():
        # Digest over ordered decisions for replay without publishing record labels.
        fingerprint = hashlib.sha256(json.dumps(pred.tolist()).encode()).hexdigest()
        rows[name] = dict(
            **meta,
            correct=int(ok[name].sum()),
            accuracy=float(ok[name].mean()),
            vs_poly=pair(ok[name], ok["Poly"]),
            vs_pick=pair(ok[name], ok[target]),
            prediction_sha256=fingerprint,
        )
    a, b = rows[target]["vs_poly"]
    p = float(binomtest(a, a + b).pvalue) if a + b else 1.0
    return dict(
        task=task,
        archive="UCR" if x.shape[1] == 1 else "UEA",
        train=len(y),
        test=len(truth),
        channels=x.shape[1],
        length=x.shape[2],
        classes=len(np.unique(y)),
        pick=target,
        paired_p=p,
        methods=rows,
    )


def holm(reports):
    largest = 0
    for i, row in enumerate(sorted(reports, key=lambda row: row["paired_p"])):
        largest = max(largest, (len(reports) - i) * row["paired_p"])
        row["holm_p"] = min(1.0, largest)


def run(root, output):
    rows = []
    for task in PREDICTIONS:
        print(f"Fitting {task}", flush=True)
        x, y, truth = load_data(root, task)
        fitted = fit_all(x, y)
        rows.append(measure(task, x, y, truth, fitted))
    holm(rows)
    versions = {m.__name__: m.__version__ for m in (np, aeon, numba, sklearn, scipy)}
    versions["python"] = platform.python_version()
    report = dict(
        versions=versions, seeds=list(SEEDS), alphas=ALPHAS.tolist(), datasets=rows
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(rows)} datasets to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archives, args.output)
