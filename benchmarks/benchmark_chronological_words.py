#!/usr/bin/env python3
"""Time chronological word evaluation on independent Pascal-coded windows.

Print JSON with raw samples in milliseconds. Each method returns the same
requested words. Compilation, transfers and numerical checks precede timing.
Pass --baseline-root pointing to the src directory of a trusted pre-Horner
checkout to include its self-contained _word_program.py implementation.
"""

import argparse
from functools import partial
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import torch

from tensorsig.offset_coded_signatures.codes import OffsetCode
from tensorsig.offset_coded_signatures.coordinates import WordSelection
from tensorsig.offset_coded_signatures.plans import LocalRealization
from tensorsig.tensor_ops.series import signature_levels_from_increments


# (window, channels, Pascal width, depth, batch, windows per batch, complexity)
# A–D reproduce the exploratory workloads. E–H vary window and batch sizes.
CASES = {
    "A": (8, 4, 4, 3, 1, 128, 2),
    "B": (8, 3, 2, 4, 1, 128, None),
    "C": (8, 2, 2, 6, 1, 16, 3),
    "D": (8, 4, 4, 4, 1, 32, 1),
    "E": (4, 2, 2, 2, 4, 64, None),
    "F": (6, 5, 3, 4, 2, 16, 0),
    "G": (12, 3, 3, 3, 2, 32, None),
    "H": (4, 2, 4, 5, 3, 8, 1),
}


def _load_baseline(root):
    path = Path(root) / "tensorsig/offset_coded_signatures/_word_program.py"
    spec = importlib.util.spec_from_file_location("_baseline_word_program", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations here
    spec.loader.exec_module(module)
    return module


def _check(methods, plan, windows, cotangent):
    """Index dense CPU levels by letter tuples using the rounded benchmark data."""
    x = windows.detach().cpu().double().requires_grad_()
    code = plan.matrix.cpu().double()
    increments = (x[..., None] * code[:, None, :]).flatten(-2)
    levels = signature_levels_from_increments(increments, plan.max_depth)
    expected = torch.cat(
        [
            level[..., *words.cpu().T]
            for level, words in zip(levels, plan.word_indices, strict=True)
        ],
        dim=-1,
    )
    grad = torch.autograd.grad(expected, x, cotangent.cpu().double())[0]
    tol = 1e-10 if windows.dtype == torch.float64 else 5e-5
    report = {"atol": tol, "rtol": tol}
    for name, method in methods.items():
        output = method(windows)
        vjp = torch.autograd.grad(output, windows, cotangent)[0]
        errors = {}
        for key, actual, reference in (
            ("value", output, expected.detach()),
            ("input_vjp", vjp, grad),
        ):
            actual = actual.detach().cpu().double()
            if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
                raise ValueError(f"Nonfinite {key} for {name}")
            torch.testing.assert_close(
                actual,
                reference,
                atol=tol,
                rtol=tol,
                msg=lambda message: f"{name} {key} failed parity. {message}",
            )
            errors[f"{key}_max_abs"] = (actual - reference).abs().max().item()
        report[name] = errors
    return report


def _measure(methods, windows, cotangent, args, *, backward):
    samples = {name: [] for name in methods}
    order = tuple(methods)
    sync = torch.mps.synchronize if windows.is_mps else lambda: None
    with torch.set_grad_enabled(backward):
        for trial in range(args.warmups + args.repeats):
            shift = trial % len(order)
            for name in order[shift:] + order[:shift]:
                sync()
                start = time.perf_counter_ns()
                output = methods[name](windows)
                if backward:
                    torch.autograd.grad(output, windows, cotangent)
                sync()
                elapsed = (time.perf_counter_ns() - start) * 1e-6
                del output
                if trial >= args.warmups:
                    samples[name].append(elapsed)
    return {
        name: {"median_ms": statistics.median(times), "samples_ms": times}
        for name, times in samples.items()
    }


def _run_case(label, args, generator, baseline):
    window, channels, width, depth, batch, count, complexity = CASES[label]
    dtype = getattr(torch, args.dtype)
    code = OffsetCode.pascal(window, width, dtype=torch.float64)
    code = code.to(dtype=dtype).to(device=args.device)
    selection = None if complexity is None else WordSelection(max_complexity=complexity)
    plan = LocalRealization(code, channels, depth).signature(selection=selection)
    methods = {}
    if baseline is not None:
        words = tuple(tuple(w) for level in plan.word_indices for w in level.tolist())
        matrix = plan.matrix
        program = baseline._compile_word_program(words, width).to(matrix.device, dtype)
        methods["baseline"] = partial(
            baseline.evaluate_word_program, code=matrix, program=program
        )
    methods["horner"] = partial(plan.evaluate, backend="sparse")
    methods["dense_gather"] = partial(plan.evaluate, backend="dense")

    def randn(*shape):
        return (
            torch.randn(shape, dtype=torch.float64, generator=generator)
            .to(dtype)
            .to(args.device)
        )

    windows = randn(batch, count, window, channels).requires_grad_()
    cotangent = randn(batch, count, plan.feature_count)
    return {
        "case": label,
        "input_shape": list(windows.shape),
        "pascal_width": width,
        "max_depth": depth,
        "max_complexity": complexity,
        "level_dimensions": plan.level_dimensions,
        "dense_features": sum(plan.output_dimension**d for d in plan.depths),
        "vs_cpu_float64": _check(methods, plan, windows, cotangent),
        "forward": _measure(methods, windows, cotangent, args, backward=False),
        "forward_and_input_vjp": _measure(
            methods, windows, cotangent, args, backward=True
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", metavar="SRC")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1 or args.warmups < 0:
        parser.error("threads and repeats must be positive, warmups nonnegative")
    if args.dtype is None:
        args.dtype = "float32" if args.device == "mps" else "float64"
    if args.device == "mps":
        if args.dtype != "float32":
            parser.error("MPS requires float32")
        if not torch.backends.mps.is_available():
            parser.error("this process cannot access MPS")
    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(args.seed)
    baseline = _load_baseline(args.baseline_root) if args.baseline_root else None
    report = {
        **vars(args),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "baseline_sha256": hashlib.sha256(
            Path(baseline.__file__).read_bytes()
        ).hexdigest()
        if baseline
        else None,
        "cases": [_run_case(label, args, generator, baseline) for label in CASES],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
