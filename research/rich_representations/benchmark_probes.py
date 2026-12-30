"""Replay the historical external comparison on its original six probes."""

import json

import numpy as np

from mechanism import EQUAL, SKEW, N, bank, capacity, population
from reservoir import SEEDS, network, states


def run():
    u, probes, y = population()
    result = {
        name: capacity(bank(u, shapes), y)
        for name, shapes in [("equal", EQUAL), ("union", EQUAL + SKEW)]
    }
    for seed in SEEDS:
        _, mean, square = states(u, *network(seed))
        for k in [27, 210]:
            z = np.column_stack([mean[:, :k], square[:, :k]])
            result[f"esn_{2 * k}_{seed}"] = capacity(z, y)
    return dict(length=N, probes=list(probes), results=result)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
