"""Post hoc FordA control for levels vs differences. See reservoir.md."""

import json
import sys

import numpy as np
from reservoir import SEEDS, dilated, ford, network, score, states


def run(path):
    x, y = ford.data(path)
    # Reuse the earlier extractor, whose first step takes differences.
    integrated = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
    np.testing.assert_allclose(np.diff(integrated, axis=1), x, atol=1e-13, rtol=0)
    raw = np.column_stack(list(dilated(integrated).values()))
    diff = np.column_stack(list(dilated(x).values()))
    assert raw.shape == diff.shape == (len(x), 420)
    train_rms = float(np.sqrt(np.mean(np.diff(x[: ford.N], axis=1) ** 2)))
    inputs = dict(levels=x, differences=np.diff(x, axis=1) / train_rms)
    refs = {}
    result = {}
    for name, z in [
        ("levels", raw),
        ("differences", diff),
        ("both_moments", np.column_stack([raw, diff])),
    ]:
        refs[name], result[name] = score(z, y)
    for signal, u in inputs.items():
        bank = raw if signal == "levels" else diff
        data = integrated if signal == "levels" else x
        wider = np.column_stack(list(dilated(data, max_gap=64).values()))
        assert wider.shape[1] == 836
        _, result[signal]["wider_moments"] = score(wider, y)
        rows = []
        for seed in SEEDS:
            _, mean, sq = states(u, *network(seed))
            mix = np.column_stack([mean[:, :210], sq[:, :210]])
            scores = {}
            for name, z in [
                ("mixed", mix),
                ("wide", np.column_stack([mean, sq])),
                ("hybrid", np.column_stack([mix, bank])),
            ]:
                ok, metrics = score(z, y)
                metrics.update(
                    only_here=int((ok & ~refs[signal]).sum()),
                    only_moments=int((~ok & refs[signal]).sum()),
                )
                scores[name] = metrics
            rows.append(dict(seed=seed, scores=scores))
            print(
                signal,
                seed,
                [m["correct"] for m in scores.values()],
                file=sys.stderr,
                flush=True,
            )
        result[signal]["reservoir_runs"] = rows
    result["difference_rms"] = train_rms
    return result


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2, allow_nan=False))
