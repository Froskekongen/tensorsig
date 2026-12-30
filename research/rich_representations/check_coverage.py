"""Mechanism coverage, projection budgets and independent finite checks.

Run with NumPy. This uses no data files and no fitted classifier.
"""

from itertools import combinations
from math import pi

import numpy as np


def patterns(counts, q, depth=4):
    """Series convolution truncated at depth. No scalar unit."""
    z = np.array([0, *q], dtype=int)
    power = np.array([1])
    total = np.zeros(depth + 1, dtype=int)
    for n in counts:
        power = np.convolve(power, z)[: depth + 1]
        total += n * power
    return list(map(int, np.cumsum(total)[1:]))


def check_prices():
    for counts, expected in [
        ((1, 5, 3), (46, 129, 224, 606, 1040)),
        ((1, 48, 32), (420, 1299, 2184, 6060, 10296)),
    ]:
        for q, price in zip(
            ([1] * 4, [3, 0, 0, 0], [2] * 4, [3] * 4, [3, 5, 7, 9]),
            expected,
            strict=True,
        ):
            assert patterns(counts, q)[-1] == price
    # Independent frequency count for a polynomial times a character.
    for m in range(1, 9):
        pairs = {
            (a, k)
            for a in range(m + 1)
            for k in range(-m, m + 1)
            if 0 < a + abs(k) <= m
        }
        assert len(pairs) == m * (m + 2)


def quadrature(order):
    """Uniform probability. Integrate separately on every smooth piece."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    cuts = np.array([-1.0, -0.6, -0.2, 0.0, 0.2, 0.6, 1.0])
    x = np.concatenate([a + (b - a) * (nodes + 1) / 2 for a, b in zip(cuts, cuts[1:])])
    w = np.concatenate([(b - a) * weights / 4 for a, b in zip(cuts, cuts[1:])])
    assert np.isclose(w.sum(), 1)
    return x, w


def design(x):
    groups = np.digitize(x, [-0.6, -0.2, 0.2, 0.6])
    features = {
        "powers": x[:, None] ** np.arange(1, 5),
        "harmonics": np.column_stack(
            [f(k * pi * x) for k in (1, 2) for f in (np.cos, np.sin)]
        ),
        "cells": np.column_stack([groups == i for i in (0, 1, 3, 4)]),
    }
    targets = np.column_stack(
        [x, np.sin(2 * pi * x), abs(x) > 0.6, np.sign(x), np.sin(3 * pi * x)]
    )
    return features, targets


def population(order):
    x, w = quadrature(order)
    features, targets = design(x)

    def center(a):
        return np.sqrt(w[:, None]) * (a - w @ a)

    y = center(targets)
    y /= np.linalg.norm(y, axis=0)
    scores = {}
    bases = {}
    for name, f in features.items():
        z = center(f)
        assert np.linalg.matrix_rank(z) == 4
        basis = np.linalg.qr(z, mode="reduced")[0]
        scores[name] = np.square(basis.T @ y).sum(0)
        bases[name] = basis if name == "powers" else z
    np.testing.assert_allclose(
        scores["powers"][[0, 3]], [1, 55 / 64], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        scores["harmonics"][[1, 3, 4]], [1, 8 / pi**2, 0], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        scores["cells"][[0, 2, 3]], [0.96, 1, 0.8], atol=1e-12, rtol=0
    )
    return scores, y, bases


def check_budget(y, bases):
    """Mandatory powers, candidate cells/harmonics, equal weight probes."""
    base = bases["powers"]
    z = np.column_stack([bases["harmonics"], bases["cells"]])
    residual = z - base @ (base.T @ z)
    assert np.linalg.matrix_rank(residual) == 8
    q = np.linalg.qr(residual, mode="reduced")[0]
    c = q.T @ y / np.sqrt(y.shape[1])
    eig, u = np.linalg.eigh(c @ c.T)

    def gain(extra):
        return np.square(extra.T @ y).sum() / y.shape[1]

    initial = gain(base)
    # Enumerate subsets after residualizing but before rotation.
    best, pair = max(
        (gain(np.linalg.qr(residual[:, indices], mode="reduced")[0]), indices)
        for indices in combinations(range(8), 2)
    )
    assert pair == (1, 3)  # Both sines.
    optimal = gain(q @ u[:, -2:])
    np.testing.assert_allclose(optimal, eig[-2:].sum(), atol=1e-12, rtol=0)
    assert best <= optimal + 1e-12 and initial + optimal <= 1 + 1e-12
    return initial, initial + best, initial + optimal


def check_labels(order, scores):
    """Expected risk for sample-mean coefficients, integrating out binary Y."""
    x, w = quadrature(order)
    s = np.sin(2 * pi * x)
    g = 0.6 * x + 0.2 * s
    assert (abs(g) <= 1).all()
    z = np.column_stack([np.ones_like(x), design(x)[0]["powers"], s])
    q = np.linalg.qr(np.sqrt(w[:, None]) * z, mode="reduced")[0]
    basis = q / np.sqrt(w[:, None])
    coef = q.T @ (np.sqrt(w) * g)
    signal = 0.02 * (1 - scores["powers"][1])
    np.testing.assert_allclose(signal, coef[-1] ** 2, atol=1e-13, rtol=0)
    p = (1 + g) / 2
    variance = w @ (
        p[:, None] * (basis - coef) ** 2 + (1 - p[:, None]) * (-basis - coef) ** 2
    )

    def risk(n, d):
        f = basis[:, :d] @ coef[:d]
        return w @ (p * (1 - f) ** 2 + (1 - p) * (-1 - f) ** 2) + variance[:d].sum() / n

    for n in (10, 69, 70, 200):
        gain = risk(n, 5) - risk(n, 6)
        np.testing.assert_allclose(gain, signal - (1 - signal) / n, atol=1e-13, rtol=0)
        assert (gain > 0) == (n >= 70)
    return signal


def main():
    check_prices()
    scores, y, bases = population(48)
    other, yy, bb = population(24)
    print("x, sin(2pi x), tail, sign, sin(3pi x)")
    for name, score in scores.items():
        np.testing.assert_allclose(score, other[name], atol=1e-12, rtol=0)
        print(name, np.round(score, 7))
    values = check_budget(y, bases)
    np.testing.assert_allclose(values, check_budget(yy, bb), atol=1e-11, rtol=0)
    print("Required, best two fixed columns, best two mixtures:", np.round(values, 7))
    delta = check_labels(48, scores)
    np.testing.assert_allclose(delta, check_labels(24, other), atol=1e-12, rtol=0)
    print(f"Added signal {delta:.9f}, lower expected squared loss from 70 labels")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for these checks")
    main()
