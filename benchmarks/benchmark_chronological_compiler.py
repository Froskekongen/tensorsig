#!/usr/bin/env python3
"""Time CPU compilation of chronological charts for ungraded code matrices.

Set PYTHONPATH to another checkout's src directory to compare revisions.
Only LocalRealization.signature() is timed. Dense reconstruction checks run
after timing. All cases are printed as JSON before exiting on a mismatch.
"""

import argparse
import json
import math
import platform
import statistics
import time

import torch

from tensorsig.offset_coded_signatures.codes import OffsetCode
from tensorsig.offset_coded_signatures.plans import LocalRealization


def _cases():
    a, b = (1, 0), (0, 1)
    yield "late_direction", torch.tensor([a, a, b], dtype=torch.float64), 1, 3
    yield "late_return", torch.tensor([a, b, b, a], dtype=torch.float64), 1, 3
    # Rebind the QR-Pascal table without its structural certificate.
    yield "qr_matrix", OffsetCode.pascal(5, 3, dtype=torch.float64).matrix, 2, 3
    bins = torch.eye(3, dtype=torch.float64).repeat_interleave(64, dim=0)
    yield "repeated_bins", bins, 1, 4


def _run_case(label, matrix, channels, depth, args, generator):
    window, width = matrix.shape
    realization = LocalRealization(OffsetCode(matrix), channels, depth)
    samples = []
    for trial in range(args.warmups + args.repeats):
        start = time.perf_counter_ns()
        plan = realization.signature()
        elapsed = (time.perf_counter_ns() - start) * 1e-6
        if trial >= args.warmups:
            samples.append(elapsed)

    windows = torch.randn(
        1, 8, window, channels, dtype=torch.float64, generator=generator
    ) / math.sqrt(window)
    if label in {"late_direction", "late_return"}:
        windows[0, 0].fill_(1)  # Include the scalar counterexamples exactly.
    dense = realization.signature(coordinates="dense")
    expected = dense.reconstruct(dense.evaluate(windows))
    actual = plan.reconstruct(plan.evaluate(windows))
    pairs = tuple(zip(actual, expected, strict=True))
    return {
        "case": label,
        "input_shape": list(windows.shape),
        "code_width": width,
        "max_depth": depth,
        "weakly_ordered_tuples_at_max_depth": math.comb(window + depth - 1, depth),
        "level_dimensions": plan.level_dimensions,
        "compile": {"median_ms": statistics.median(samples), "samples_ms": samples},
        "max_abs_by_level": [float((x - y).abs().max()) for x, y in pairs],
        "passed": all(torch.allclose(x, y, atol=1e-10, rtol=1e-10) for x, y in pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1 or args.warmups < 0:
        parser.error("threads and repeats must be positive, warmups nonnegative")
    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(args.seed)
    cases = [_run_case(*case, args, generator) for case in _cases()]
    report = {
        **vars(args),
        "device": "cpu",
        "dtype": "float64",
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cases": cases,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(case["passed"] for case in cases):
        raise SystemExit("Chronological reconstruction disagrees with dense output.")


if __name__ == "__main__":
    main()
