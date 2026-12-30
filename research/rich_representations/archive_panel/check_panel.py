"""Independent synthetic feature checks for PLAN.md. No datasets or training."""

import sys
from itertools import combinations, product
from math import cos, pi
from pathlib import Path

import numpy as np

from panel_features import cross, excursion, features

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "pooled_signatures" / "reclocking")
)
from compare_rocket import dilated  # noqa: E402


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)


def reference_poly(x):
    """Interleave independent historical FordA banks in the original key order."""
    banks = [dilated(channel) for channel in x.transpose(1, 0, 2)]
    return np.column_stack([b[k] for k in banks[0] for b in banks])[:, :420]


def direct_position(z, u):
    out = []
    for k in range(1, 43):
        for block in (z, z**2, u, u**2):
            for row in block:
                n = len(row)
                out.append(
                    sum(v * cos(pi * k * (i + 0.5) / n) for i, v in enumerate(row)) / n
                )
                if len(out) == 168:
                    return out


def direct_lags(blocks):
    """Direct valid-start sums, allowing each response to have its own length."""
    out = [row.mean() for block in blocks for row in block]
    for d in range(1, 169):
        for a, b in product(blocks, repeat=2):
            for row, later in zip(a, b, strict=True):
                pairs = list(zip(row, later[d:]))
                out.append(sum(v * w for v, w in pairs) / len(pairs))
                if len(out) == 168:
                    return out


def direct_envelope(z):
    blocks = []
    h = 1
    n = z.shape[1]
    while 4 * h <= n:
        blocks.append(
            np.column_stack(
                [
                    abs(z[:, i : i + h].mean(1) - z[:, i + h : i + 2 * h].mean(1))
                    for i in range(n - 2 * h + 1)
                ]
            )
        )
        h *= 2
    return direct_lags(blocks)


def direct_excursion(z, threshold):
    positive = z - threshold[:, None]
    negative = -z - threshold[:, None]
    return direct_lags(
        [positive > 0, negative > 0, positive.clip(min=0), negative.clip(min=0)]
    )


def direct_cross(z, sign):
    out = []
    n = z.shape[1]
    for d in range(1, n):
        for a, b in combinations(z, 2):
            out.append(
                sum(a[i] * b[i + d] + sign * b[i] * a[i + d] for i in range(n - d))
                / (n - d)
            )
            if len(out) == 168:
                return out


def check(channels):
    rng = np.random.default_rng(4319 + channels)
    x = rng.normal(size=(6, channels, 96))
    x *= np.arange(1, channels + 1)[None, :, None]
    n = 3
    z = x - x.mean(axis=-1, keepdims=True)
    u = np.diff(x, axis=-1)
    threshold = np.sqrt((z[:n] ** 2).mean(axis=(0, 2))) / 2
    archived = features(x.copy(), n)
    expected = {
        "Poly",
        "Core",
        "LevelPoly",
        "Level",
        "Position",
        "Excursion",
        "Envelope",
    }
    if channels > 1:
        expected.update({"Orientation", "Symmetric"})
    assert set(archived) == expected
    close(archived["Poly"], reference_poly(x))
    # The historical function takes first differences internally.
    integrated = np.pad(z.cumsum(-1), ((0, 0), (0, 0), (1, 0)))
    close(archived["LevelPoly"], reference_poly(integrated))
    assert np.count_nonzero(archived["LevelPoly"][:, :channels]) == 0
    close(archived["Level"][:, 252:], archived["LevelPoly"][:, :168])
    close(archived["Core"], archived["Poly"][:, :252])

    # Neither a large held-out outlier nor dropping the final case may
    # change any other row, including previously unseen records.
    changed = x.copy()
    changed[-1] *= 100
    outlier = features(changed, n)
    prefix = features(x[:-1].copy(), n)
    shifted = features(x + rng.normal(size=(len(x), channels, 1)), n)
    for key, values in archived.items():
        assert values.shape == (len(x), 252 if key == "Core" else 420)
        assert values.dtype == np.float64 and np.isfinite(values).all()
        if key != "LevelPoly":
            np.testing.assert_array_equal(values[:, :252], archived["Core"])
        close(outlier[key][:-1], values[:-1])
        close(prefix[key], values[:-1])
        close(shifted[key], values)

    for i in (0, n):
        close(archived["Position"][i, 252:], direct_position(z[i], u[i]))
        close(archived["Excursion"][i, 252:], direct_excursion(z[i], threshold))
        close(archived["Envelope"][i, 252:], direct_envelope(z[i]))
    if channels > 1:
        for key, sign in (("Orientation", -1), ("Symmetric", 1)):
            extras = archived[key][:, 252:]
            close(extras[n], direct_cross(z[n], sign))
            close(cross(z[:, :, ::-1], 168, sign), sign * extras)
    print(f"{channels} channel(s) passed historical, direct, width and split checks")


def check_ties():
    # Training RMS 2 gives threshold 1. Neither endpoint is an excursion.
    z = np.tile(np.array([[[-2.0, 2.0]], [[-1.0, 1.0]]]), (1, 1, 48))
    values = excursion(z, 1, 168)
    close(values[0, :4], [0.5] * 4)
    close(values[1], np.zeros(168))
    print("Threshold ties excluded on both sides")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    for count in (1, 3, 6):
        check(count)
    check_ties()
