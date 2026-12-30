"""Deterministic 420-column maps for the frozen UCR/UEA study.

Inputs have axes (case, channel, time). Only Excursion fits a statistic,
using the training prefix. Every transform is independent of labels.
"""

from itertools import combinations, islice, product

import numpy as np

WIDTH = 420
CORE = 252
EXTRA = WIDTH - CORE


def collect(blocks, width, channels):
    """Blocks have shape (cases, channels) with channels varying fastest."""
    if width % channels:
        raise ValueError("Choose a whole number of channel blocks")
    matrix = np.column_stack(list(islice(blocks, width // channels)))
    if matrix.shape[1] != width or not np.isfinite(matrix).all():
        raise ValueError("Insufficient valid features")
    return matrix


def polynomial_keys(length):
    """Unique left-anchored moments in the FordA pilot's order."""
    seen = set()
    for d in range(1, 33):
        if 2 * d >= length:
            break
        for m in range(1, 5):
            for a in range(1, m + 1):
                for b in range(m - a + 1):
                    key = (0,) * a + (d,) * b + (2 * d,) * (m - a - b)
                    if key not in seen:
                        seen.add(key)
                        yield key


def poly(x, width):
    """x already contains the signal, e.g. increments or centered levels."""
    length = x.shape[2]

    def blocks():
        for key in polynomial_keys(length):
            end = length - key[-1]
            term = x[:, :, :end].copy()
            for offset in key[1:]:
                term *= x[:, :, offset : offset + end]
            yield term.sum(axis=2) / (length + 2)

    return collect(blocks(), width, x.shape[1])


def position(z, u, width):
    def blocks():
        signals = (z, z**2, u, u**2)
        for k in range(1, u.shape[2]):
            for v in signals:
                length = v.shape[2]
                weights = np.cos(np.pi * k * (np.arange(length) + 0.5) / length)
                yield (v * weights).mean(axis=2)

    return collect(blocks(), width, z.shape[1])


def aligned(signals, width):
    """Individual means, then products aligned by valid start."""

    def blocks():
        for v in signals:
            yield v.mean(axis=2)
        for d in range(1, max(v.shape[2] for v in signals)):
            for a, b in product(signals, repeat=2):
                end = min(a.shape[2], b.shape[2] - d)
                if end > 0:
                    yield (a[:, :, :end] * b[:, :, d : d + end]).mean(axis=2)

    return collect(blocks(), width, signals[0].shape[1])


def excursion(z, n_train, width):
    threshold = 0.5 * np.sqrt((z[:n_train] ** 2).mean(axis=(0, 2), keepdims=True))
    return aligned(
        [
            (z > threshold).astype(float),
            (z < -threshold).astype(float),
            np.maximum(z - threshold, 0),
            np.maximum(-z - threshold, 0),
        ],
        width,
    )


def envelope(z, width):
    prefix = np.pad(z.cumsum(axis=2), ((0, 0), (0, 0), (1, 0)))
    details = []
    h = 1
    while 4 * h <= z.shape[2]:
        delta = prefix[:, :, 2 * h :] - 2 * prefix[:, :, h:-h] + prefix[:, :, : -2 * h]
        details.append(np.abs(delta) / h)
        h *= 2
    return aligned(details, width)


def cross(z, width, sign):
    """Lagged skew (-1) or symmetric (+1) products between axes."""

    def blocks():
        for d in range(1, z.shape[2]):
            for a, b in combinations(range(z.shape[1]), 2):
                ab = z[:, a, :-d] * z[:, b, d:]
                ba = z[:, b, :-d] * z[:, a, d:]
                yield (ab + sign * ba).mean(axis=1, keepdims=True)

    return collect(blocks(), width, 1)


def features(x, n_train):
    x = np.asarray(x, dtype=np.float64)
    u = np.diff(x, axis=2)
    z = x - x.mean(axis=2, keepdims=True)
    full = poly(u, WIDTH)
    core = full[:, :CORE]
    level = poly(z, WIDTH)
    # The first moment of every centered channel vanishes identically.
    # Never let StandardScaler amplify floating-point summation residuals.
    level[:, : x.shape[1]] = 0.0
    extra = {
        "Level": level[:, :EXTRA],
        "Position": position(z, u, EXTRA),
        "Excursion": excursion(z, n_train, EXTRA),
        "Envelope": envelope(z, EXTRA),
    }
    if x.shape[1] > 1:
        extra.update(Orientation=cross(z, EXTRA, -1), Symmetric=cross(z, EXTRA, 1))
    result = {"Poly": full, "Core": core, "LevelPoly": level}
    for name, matrix in extra.items():
        result[name] = np.column_stack((core, matrix))
    return result
