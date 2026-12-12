"""Row bases adapted to the order of a finite sequence of vectors."""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class OrderedBasis:
    """Ordered pivot indices and a basis adapted to their prefix spans."""

    indices: tuple[int, ...]
    vectors: Tensor


def _integer_row(row: list[float]) -> list[int]:
    """Clear powers of two without rounding any represented entry."""
    ratios = [value.as_integer_ratio() for value in row]
    scale = max(denominator for _, denominator in ratios)
    return [numerator * (scale // denominator) for numerator, denominator in ratios]


def _exact_pivots(rows: Tensor, candidates: tuple[int, ...]) -> OrderedBasis:
    """Resolve dependent or nearly parallel rows by fraction-free Gram-Schmidt.

    Only the pivot decisions are exact. Normalize the orthogonal directions
    back into floating point for use in tensor products.
    """
    selected = []
    directions = []
    for index in candidates:
        row = _integer_row(rows[index].tolist())
        for vector in directions:
            dot = math.sumprod(row, vector)
            if dot:
                norm_sq = math.sumprod(vector, vector)
                row = [norm_sq * x - dot * y for x, y in zip(row, vector)]
                divisor = math.gcd(*row)
                if divisor:
                    row = [x // divisor for x in row]
        if any(row):
            selected.append(index)
            directions.append(row)
            if len(selected) == rows.shape[1]:
                break

    # Scaling before conversion avoids overflow for large integer coordinates.
    scaled = []
    for row in directions:
        scale = max(map(abs, row))
        scaled.append([x / scale for x in row])
    vectors = rows.new_tensor(scaled).reshape(-1, rows.shape[1])
    return OrderedBasis(tuple(selected), vectors / vectors.norm(dim=1, keepdim=True))


def suffix_bases(rows: Tensor) -> tuple[OrderedBasis, ...]:
    """Greedily retain each row that increases the span, for every start.

    A row skipped in the next suffix is a combination of earlier rows there,
    so prepending a row cannot make it necessary. Each step tests at most
    width + 1 candidates. Use unpivoted QR for well-separated rows, retaining
    their original order, and resolve ambiguous pivots on the stored dyadics.
    """
    count, width = rows.shape
    empty = OrderedBasis((), rows.new_empty(0, width))
    bases = [empty] * (count + 1)
    threshold = math.sqrt(torch.finfo(rows.dtype).eps)
    for start in reversed(range(count)):
        tail = bases[start + 1]
        if tail.indices and torch.equal(rows[start], rows[tail.indices[0]]):
            # A run of identical rows only changes the first admissible offset.
            bases[start] = OrderedBasis((start, *tail.indices[1:]), tail.vectors)
            continue
        candidates = (start, *tail.indices)
        leading = candidates[:width]
        block = rows[list(leading)]
        # Unpivoted QR diagonals alone do not reveal near-dependence.
        singular = torch.linalg.svdvals(block)
        if singular[-1] > threshold * singular[0]:
            q, _ = torch.linalg.qr(block.T, mode="reduced")
            bases[start] = OrderedBasis(leading, q.T)
        else:
            bases[start] = _exact_pivots(rows, candidates)
    return tuple(bases)


def _resolve_rank_tolerance(matrix: Tensor, tolerance: float | None) -> float:
    """Resolve the absolute singular-value cutoff used for numerical rank."""
    if tolerance is not None:
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("rank_tolerance must be finite and non-negative.")
        return float(tolerance)
    if matrix.numel() == 0 or min(matrix.shape) == 0:
        return 0.0
    largest = float(torch.linalg.svdvals(matrix)[0])
    return torch.finfo(matrix.dtype).eps * max(matrix.shape) * largest


def _rank_revealing_subspaces(
    matrix: Tensor,
    tolerance: float | None,
    *,
    scale_floor: float = 0.0,
) -> tuple[Tensor, Tensor, float]:
    """Return SVD-truncated row/column subspaces and the resolved tolerance."""
    resolved = (
        _resolve_rank_tolerance(matrix, tolerance) if tolerance is not None else 0.0
    )
    if matrix.numel() == 0 or min(matrix.shape) == 0:
        return (
            matrix.new_empty(matrix.shape[0], 0),
            matrix.new_empty(matrix.shape[1], 0),
            resolved,
        )
    left, singular_values, right_transpose = torch.linalg.svd(
        matrix,
        full_matrices=False,
    )
    if tolerance is None:
        resolved = (
            torch.finfo(matrix.dtype).eps
            * max(matrix.shape)
            * max(scale_floor, float(singular_values[0]))
        )
    rank = int((singular_values > resolved).sum().item())
    return left[:, :rank], right_transpose[:rank].T, resolved


def _ordered_independent_rows(
    row_subspace: Tensor,
    ordered_indices: Sequence[int],
) -> tuple[int, ...]:
    """Select ordered coordinate rows from an orthonormal numerical subspace."""
    rank = row_subspace.shape[1]
    if rank == 0:
        return ()
    orthogonal = torch.empty(
        rank,
        0,
        dtype=row_subspace.dtype,
        device=row_subspace.device,
    )
    tolerance = math.sqrt(torch.finfo(row_subspace.dtype).eps) * max(row_subspace.shape)
    selected = []
    for index in ordered_indices:
        residual = row_subspace[index]
        if orthogonal.shape[1]:
            residual = residual - orthogonal @ (orthogonal.T @ residual)
            residual = residual - orthogonal @ (orthogonal.T @ residual)
        norm = float(residual.norm())
        if norm <= tolerance:
            continue
        selected.append(int(index))
        orthogonal = torch.cat(
            (orthogonal, (residual / norm).unsqueeze(1)),
            dim=1,
        )
        if len(selected) == rank:
            break
    if len(selected) != rank:
        raise RuntimeError("Could not select the numerical subspace coordinates.")
    return tuple(selected)


def _null_space(matrix: Tensor, tolerance: float) -> Tensor:
    """Return a column basis for the numerical null space."""
    if matrix.shape[1] == 0:
        return torch.empty(0, 0, dtype=matrix.dtype, device=matrix.device)
    if matrix.shape[0] == 0:
        return torch.eye(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
    _, singular_values, right = torch.linalg.svd(matrix, full_matrices=True)
    rank = int((singular_values > tolerance).sum().item())
    return right[rank:].T
