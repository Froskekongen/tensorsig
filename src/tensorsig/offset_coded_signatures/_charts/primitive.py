"""Compile minimal primitive-coordinate charts for fixed offset codes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from tensorsig.algebra._ordered_basis import (
    _null_space,
    _ordered_independent_rows,
    _rank_revealing_subspaces,
)
from tensorsig.algebra.eulerian import eulerian_project_columns
from tensorsig.algebra.lyndon import lyndon_words
from tensorsig.algebra.lyndon_words import WordsBasisElement

from .chronological import _ChronologicalLevel, _build_signature_source_basis


def _flat_word_index(word: Sequence[int], width: int) -> int:
    index = 0
    for letter in word:
        index = index * width + int(letter) - 1
    return index


def _word_temporal_degree(word: Sequence[int], code_dim: int) -> int:
    """Return temporal weight for the channel-major projected alphabet."""
    return sum((int(letter) - 1) % code_dim for letter in word)


@dataclass(frozen=True)
class _PrimitiveLevel:
    """Compiled primitive coordinates for one homogeneous degree."""

    signature_basis: _ChronologicalLevel
    ambient_words: tuple[WordsBasisElement, ...]
    feature_matrix: Tensor
    ambient_decoder: Tensor | None
    primitive_dimension: int
    rank_tolerance: float
    chart_margin: float | None
    _runtime_cache: dict[
        tuple[torch.device, torch.dtype],
        tuple[Tensor, Tensor, Tensor | None],
    ] = field(init=False, default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        source_dimension = self.signature_basis.feature_count
        if (
            self.feature_matrix.ndim != 2
            or self.feature_matrix.shape[1] != source_dimension
        ):
            raise ValueError("feature_matrix has an invalid source dimension.")
        if self.primitive_dimension < self.feature_count:
            raise ValueError(
                "primitive_dimension cannot be smaller than feature_count."
            )
        if self.ambient_decoder is not None and self.ambient_decoder.shape != (
            len(self.ambient_words),
            self.feature_count,
        ):
            raise ValueError("ambient_decoder has an invalid shape.")
        if self.is_lossless and self.ambient_decoder is None:
            raise ValueError("A lossless primitive level requires an ambient decoder.")

    @property
    def depth(self) -> int:
        return self.signature_basis.depth

    @property
    def feature_count(self) -> int:
        return int(self.feature_matrix.shape[0])

    @property
    def is_lossless(self) -> bool:
        return self.feature_count == self.primitive_dimension

    def runtime_tensors(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        key = (device, dtype)
        cached = self._runtime_cache.get(key)
        if cached is not None:
            return cached
        bound = (
            self.signature_basis.flat_indices.to(device=device),
            self.feature_matrix.to(device=device, dtype=dtype),
            (
                None
                if self.ambient_decoder is None
                else self.ambient_decoder.to(device=device, dtype=dtype)
            ),
        )
        self._runtime_cache[key] = bound
        return bound


def compile_primitive_chart(
    offset_code: Tensor,
    in_channels: int,
    depth: int,
    *,
    max_degree: int | None = None,
    rank_tolerance: float | None = None,
    value_basis: Tensor | None = None,
) -> _PrimitiveLevel:
    """Compile a minimal local primitive chart for one degree."""
    if offset_code.ndim != 2:
        raise ValueError("offset_code must have shape (kernel_size, code_dim).")
    if not offset_code.dtype.is_floating_point:
        raise ValueError("offset_code must have a floating-point dtype.")
    if in_channels < 1:
        raise ValueError("in_channels must be positive.")
    if depth < 1:
        raise ValueError("depth must be positive.")
    if max_degree is not None and (
        not isinstance(max_degree, int)
        or isinstance(max_degree, bool)
        or max_degree < 0
    ):
        raise ValueError("max_degree must be a non-negative integer or None.")

    code = offset_code.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(code).all():
        raise ValueError("offset_code must contain only finite values.")
    kernel_size, code_dim = map(int, code.shape)
    if code_dim < 1 or code_dim > kernel_size:
        raise ValueError("code_dim must satisfy 1 <= code_dim <= kernel_size.")

    signature_basis = _build_signature_source_basis(
        code,
        in_channels=in_channels,
        depth=depth,
        rank_tolerance=rank_tolerance,
        value_basis=value_basis,
    )
    width = code_dim * in_channels
    primitive_values = eulerian_project_columns(
        signature_basis.reconstruction_matrix,
        width,
        depth,
    )
    ambient_words = tuple(
        word for word in lyndon_words(width, depth) if len(word) == depth
    )
    ambient_indices = torch.tensor(
        [_flat_word_index(word, width) for word in ambient_words],
        dtype=torch.long,
    )
    ambient_coordinates = primitive_values.index_select(0, ambient_indices)
    # The projection can annihilate the entire normalized coordinate map.
    # In that case its own largest singular value measures only roundoff.
    primitive_subspace, _, tolerance = _rank_revealing_subspaces(
        ambient_coordinates, rank_tolerance, scale_floor=1.0
    )
    primitive_dimension = primitive_subspace.shape[1]
    ordered_indices = sorted(
        range(len(ambient_words)),
        key=lambda index: (
            _word_temporal_degree(ambient_words[index], code_dim),
            ambient_words[index],
        ),
    )
    selected = torch.tensor(
        _ordered_independent_rows(
            primitive_subspace,
            ordered_indices,
        ),
        dtype=torch.long,
    )
    base_coordinates = ambient_coordinates.index_select(0, selected)

    if primitive_dimension:
        reconstruction = torch.linalg.lstsq(
            base_coordinates.T,
            ambient_coordinates.T,
        ).solution.T
    else:
        reconstruction = torch.empty(
            len(ambient_words),
            0,
            dtype=torch.float64,
        )

    source_degrees = signature_basis.temporal_degree
    if max_degree is None or not torch.any(source_degrees > max_degree):
        feature_matrix = base_coordinates
        decoder: Tensor | None = reconstruction
    else:
        high_matrix = base_coordinates[:, source_degrees > max_degree].T
        # A restriction can vanish identically up to projection roundoff.
        # Keep the cutoff from the full primitive map in that case as well.
        transform = _null_space(high_matrix, tolerance)
        feature_matrix = transform.T @ base_coordinates
        decoder = (
            reconstruction @ transform
            if transform.shape[1] == primitive_dimension
            else None
        )

    return _PrimitiveLevel(
        signature_basis=signature_basis,
        ambient_words=ambient_words,
        feature_matrix=feature_matrix,
        ambient_decoder=decoder,
        primitive_dimension=primitive_dimension,
        rank_tolerance=tolerance,
        chart_margin=(
            float(torch.linalg.svdvals(base_coordinates)[-1])
            if base_coordinates.numel()
            else None
        ),
    )
