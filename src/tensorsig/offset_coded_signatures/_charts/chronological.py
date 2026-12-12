"""Canonical chronological word coordinates for coded local signatures."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import itertools
import math

import torch
from torch import Tensor

from tensorsig.algebra._ordered_basis import (
    OrderedBasis,
    _ordered_independent_rows,
    _rank_revealing_subspaces,
    suffix_bases,
)
from tensorsig.tensor_ops.products import tensor_product

from .colored_descent import (
    generic_scalar_dimension,
    generic_scalar_dimensions,
    ribbon_dimension,
    pivot_dimensions,
)
from ..coordinates import WordSelection
from ..offset_patterns import (
    symmetric_run_channel_tuples,
)
from .._word_program import (
    _compile_word_program,
    evaluate_word_program,
)


@dataclass(frozen=True, eq=False, init=False)
class _ChronologicalLevel:
    """Per-level coordinate metadata, independent of its execution program."""

    reconstruction_matrix: Tensor | None
    temporal_indices: Tensor
    channel_indices: Tensor
    descent_mask: Tensor
    window: int
    code_dimension: int
    channels: int
    depth: int
    full_feature_count: int
    selection: WordSelection | None
    words: tuple[tuple[int, ...], ...]
    _flat_indices: Tensor | None
    _device_indices: dict[torch.device, Tensor]

    def __init__(
        self,
        reconstruction_matrix: Tensor | None,
        flat_indices: Tensor | None,
        temporal_indices: Tensor,
        channel_indices: Tensor,
        descent_mask: Tensor,
        window: int,
        code_dimension: int,
        channels: int,
        depth: int,
        full_feature_count: int,
        selection: WordSelection | None = None,
    ) -> None:
        for name, value in (
            ("reconstruction_matrix", reconstruction_matrix),
            ("_flat_indices", flat_indices),
            ("_device_indices", {}),
            ("temporal_indices", temporal_indices),
            ("channel_indices", channel_indices),
            ("descent_mask", descent_mask),
            ("window", window),
            ("code_dimension", code_dimension),
            ("channels", channels),
            ("depth", depth),
            ("full_feature_count", full_feature_count),
            ("selection", selection),
        ):
            object.__setattr__(self, name, value)
        self.__post_init__()
        object.__setattr__(
            self, "words", tuple(tuple(row) for row in self.letters.cpu().tolist())
        )

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be positive.")
        if self.code_dimension < 1 or self.code_dimension > self.window:
            raise ValueError("code_dimension must satisfy 1 <= P <= window.")
        if self.channels < 1:
            raise ValueError("channels must be positive.")
        if self.depth < 1:
            raise ValueError("depth must be positive.")
        if self.selection is not None and not isinstance(self.selection, WordSelection):
            raise TypeError("selection must be a WordSelection.")
        count = len(self.temporal_indices)
        if self.temporal_indices.shape != (count, self.depth):
            raise ValueError("temporal_indices has an invalid shape.")
        if self.channel_indices.shape != (count, self.depth):
            raise ValueError("channel_indices has an invalid shape.")
        if self.descent_mask.shape != (count, self.depth - 1):
            raise ValueError("descent_mask has an invalid shape.")
        indices = (self.temporal_indices, self.channel_indices)
        if self._flat_indices is not None:
            if self._flat_indices.shape != (count,):
                raise ValueError("flat_indices has an invalid shape.")
            indices += (self._flat_indices,)
        if any(value.dtype != torch.long for value in indices):
            raise ValueError("compiled word indices must have dtype torch.long.")
        if self.descent_mask.dtype != torch.bool:
            raise ValueError("descent_mask must have dtype torch.bool.")
        if len({value.device for value in (*indices, self.descent_mask)}) != 1:
            raise ValueError("compiled word metadata must share one device.")
        if (
            self.reconstruction_matrix is not None
            and self.reconstruction_matrix.shape != (self.ambient_dimension, count)
        ):
            raise ValueError("reconstruction_matrix has an invalid shape.")

    @property
    def alphabet_width(self) -> int:
        return self.channels * self.code_dimension

    @property
    def ambient_dimension(self) -> int:
        return self.alphabet_width**self.depth

    @property
    def feature_count(self) -> int:
        return len(self.temporal_indices)

    @property
    def is_lossless(self) -> bool:
        return self.feature_count == self.full_feature_count

    @property
    def letters(self) -> Tensor:
        """Channel-major letters, without encoding an entire word as an int64."""
        return self.channel_indices * self.code_dimension + self.temporal_indices

    @property
    def flat_indices(self) -> Tensor:
        """Dense tensor indices, checked only when a dense consumer needs them."""
        if self._flat_indices is None:
            object.__setattr__(
                self,
                "_flat_indices",
                _flat_word_indices(self.words, self.alphabet_width, self.device),
            )
        return self._flat_indices

    def indices_on(self, device: torch.device) -> Tensor:
        """Bind the dense gather lazily and reuse it across windows."""
        if device not in self._device_indices:
            # Backward through index_select saves these indices even when the
            # first request came from an inference-only warmup.
            with torch.inference_mode(False):
                self._device_indices[device] = self.flat_indices.to(device)
        return self._device_indices[device]

    @property
    def temporal_degree(self) -> Tensor:
        return self.temporal_indices.sum(dim=1)

    @property
    def descent_count(self) -> Tensor:
        return self.descent_mask.sum(dim=1)

    @property
    def complexity(self) -> Tensor:
        return self.temporal_degree + self.descent_count

    @property
    def device(self) -> torch.device:
        return self.temporal_indices.device


def _flat_word_indices(
    words: tuple[tuple[int, ...], ...],
    width: int,
    device: torch.device | str | None = None,
) -> Tensor:
    rows = []
    for word in words:
        index = 0
        for letter in word:
            index = index * width + letter
        if index > torch.iinfo(torch.long).max:
            raise OverflowError(
                "Dense tensor word indices exceed int64; use compact word coordinates."
            )
        rows.append(index)
    return torch.tensor(rows, device=device, dtype=torch.long)


def _admissible_words(
    window: int,
    code_dimension: int,
    channels: int,
    depth: int,
    *,
    selection: WordSelection | None = None,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Extend only prefixes that can meet the requested degree and descent bounds."""
    selection = (selection or WordSelection())._for_depth(depth)
    complexity = window - 1
    if selection.max_complexity is not None:
        complexity = min(complexity, selection.max_complexity)
    degree_limit = selection.max_temporal_degree
    descent_limit = selection.max_channel_descents
    allowed = selection.descent_sets

    # A prefix's descent set can be incomplete. For example, requesting
    # exactly (2,) needs descent-free prefixes at lengths one and two.
    frontier = [((), 0, (), -1)]
    levels = []
    for position in range(depth):
        possible = (
            None
            if allowed is None
            else {tuple(cut for cut in cuts if cut <= position) for cuts in allowed}
        )
        next_frontier = []
        words = []
        for prefix, degree, cuts, previous in frontier:
            for channel in range(channels):
                descents = (*cuts, position) if previous > channel else cuts
                if possible is not None and descents not in possible:
                    continue
                if descent_limit is not None and len(descents) > descent_limit:
                    continue
                remaining = complexity - len(descents) - degree
                if degree_limit is not None:
                    remaining = min(remaining, degree_limit - degree)
                for temporal in range(min(code_dimension, remaining + 1)):
                    word = (*prefix, channel * code_dimension + temporal)
                    next_frontier.append((word, degree + temporal, descents, channel))
                    if allowed is None or descents in allowed:
                        words.append(word)
        levels.append(tuple(words))
        frontier = next_frontier
    return tuple(levels)


def _composition_from_cuts(depth: int, cuts: tuple[int, ...]) -> tuple[int, ...]:
    boundaries = (0, *cuts, depth)
    return tuple(
        boundaries[index + 1] - boundaries[index]
        for index in range(len(boundaries) - 1)
    )


def _descent_orbit_section(
    in_channels: int,
    depth: int,
    cuts: tuple[int, ...],
) -> Tensor:
    """Return the canonical exact-descent orbit sums for one cut set."""
    composition = _composition_from_cuts(depth, cuts)
    representatives = tuple(
        word
        for word in symmetric_run_channel_tuples(in_channels, composition)
        if tuple(
            position
            for position in range(1, depth)
            if word[position - 1] > word[position]
        )
        == cuts
    )
    expected_count = ribbon_dimension(in_channels, depth, cuts)
    if len(representatives) != expected_count:
        raise RuntimeError("Exact-descent word count disagrees with ribbon dimension.")
    representative_indices = {
        representative: index for index, representative in enumerate(representatives)
    }
    matrix = torch.zeros(
        in_channels**depth,
        len(representatives),
        dtype=torch.float64,
    )
    boundaries = tuple(itertools.accumulate((0, *composition)))
    for row, word in enumerate(itertools.product(range(in_channels), repeat=depth)):
        representative = tuple(
            channel
            for start, stop in zip(boundaries, boundaries[1:])
            for channel in sorted(word[start:stop])
        )
        column = representative_indices.get(representative)
        if column is not None:
            matrix[row, column] = 1.0
    return matrix


# One float64 matrix of this size occupies 256 MiB. A solve or SVD needs
# additional workspace. Structural charts never construct this matrix.
_MAX_VALUE_ENTRIES = 1 << 25


def _temporal_columns(
    bases: tuple[OrderedBasis, ...], depth: int, cuts: tuple[int, ...]
) -> Iterator[Tensor]:
    """Walk the pivot tree for a single exact channel descent set.

    A skipped row is spanned by earlier pivots, each of which allows every
    suffix of the skipped row. This also permits orthogonalizing a pivot
    against its predecessors. Independence follows recursively by separating
    the independent children at each node.
    """

    def visit(position: int, start: int, prefix: Tensor) -> Iterator[Tensor]:
        if position == depth:
            yield prefix
            return
        basis = bases[start + (position in cuts)]
        for offset, vector in zip(basis.indices, basis.vectors, strict=True):
            product = tensor_product(prefix, vector)
            yield from visit(position + 1, offset, product)

    yield from visit(0, 0, bases[0].vectors.new_ones(()))


def _canonical_value_basis(
    code: Tensor,
    in_channels: int,
    depth: int,
    *,
    bases: tuple[OrderedBasis, ...] | None = None,
    dimension: int | None = None,
) -> Tensor:
    """Build an independent family for the full chronological value span."""
    if bases is None:
        bases = suffix_bases(code)
    if dimension is None:
        dimension = pivot_dimensions(
            tuple(basis.indices for basis in bases), in_channels, depth
        )[-1]
    ambient = (in_channels * code.shape[1]) ** depth
    if ambient * max(1, dimension) > _MAX_VALUE_ENTRIES:
        raise ValueError(
            f"Numerical chronological chart ({ambient} x {dimension}) exceeds "
            "the compile budget. Reduce depth or use dense signature coordinates."
        )
    result = code.new_empty(ambient, dimension)
    if not dimension:
        return result
    # The ambient layout interleaves channel and temporal axes, with the
    # channel the major index of each letter.
    axes = tuple(axis for i in range(depth) for axis in (i, depth + i))
    column = 0
    # Each strict cut consumes another nonzero row. Skip impossible cuts
    # before allocating their (potentially much larger) channel sections.
    nonzero = int(code.any(dim=1).sum())
    cut_levels = min(depth, nonzero) if in_channels > 1 else 1
    for count in range(cut_levels):
        for cuts in itertools.combinations(range(1, depth), count):
            section = _descent_orbit_section(in_channels, depth, cuts)
            size = section.shape[1]
            if not size:
                continue
            channels = section.reshape(*([in_channels] * depth), size)
            for temporal in _temporal_columns(bases, depth, cuts):
                block = tensor_product(channels, temporal)
                result[:, column : column + size] = (
                    block.movedim(depth, -1).permute(*axes, -1).reshape(ambient, size)
                )
                column += size
    if column != dimension:
        raise RuntimeError("Chronological pivot count disagrees with the value basis.")
    return result


def _value_bases(
    code: Tensor, channels: int, depths: tuple[int, ...], rank_tolerance: float | None
) -> Iterator[Tensor]:
    """Share suffix pivots and counts across the requested numerical levels."""
    if (code.shape[1] * channels) ** max(depths) > _MAX_VALUE_ENTRIES:
        raise ValueError(
            "Ambient dimension exceeds the numerical chart compile budget. "
            "Reduce depth or use dense signature coordinates."
        )
    bases = suffix_bases(code)
    if rank_tolerance is not None:
        # An explicit absolute cutoff refers to the unscaled global matrix.
        bases = tuple(
            OrderedBasis(basis.indices, code[list(basis.indices)]) for basis in bases
        )
    dimensions = pivot_dimensions(
        tuple(basis.indices for basis in bases), channels, max(depths)
    )
    for depth in depths:
        yield _canonical_value_basis(
            code, channels, depth, bases=bases, dimension=dimensions[depth - 1]
        )


class _InadmissibleChart(ValueError):
    """The standard words cannot stably recover the chronological span."""


def _build_chronological_level(
    code: Tensor,
    channels: int,
    depth: int,
    *,
    selection: WordSelection | None = None,
    value_basis: Tensor | None = None,
) -> _ChronologicalLevel:
    """Build canonical chronological coordinates and their dense decoder.

    The unpruned basis is canonical for raw Pascal/Newton coordinates. The same
    word indices also define a basis for codes in the generic admissible-word
    chart, including the repository's ordered QR-Pascal code. QR coordinates
    retain the degree filtration but are not numerically equal to raw Pascal
    coordinates.

    Parameters
    ----------
    code : Tensor
        Fixed offset code with shape ``(window, code_dimension)``.
    channels : int
        Signal-channel dimension.
    depth : int
        Homogeneous signature degree.
    selection : WordSelection, optional
        Explicit coordinate-selection specification.
    value_basis : Tensor, optional
        Precomputed chronological columns shared with numerical chart selection.

    Returns
    -------
    _ChronologicalLevel
        Direct word indices, retained labels, and a dense reconstruction map.
    """
    if code.ndim != 2:
        raise ValueError("code must have shape (window, code_dimension).")
    if not code.dtype.is_floating_point:
        raise ValueError("code must have a floating-point dtype.")
    if channels < 1:
        raise ValueError("channels must be positive.")
    if depth < 1:
        raise ValueError("depth must be positive.")
    if selection is not None and not isinstance(selection, WordSelection):
        raise TypeError("selection must be a WordSelection.")
    effective_selection = selection or WordSelection()
    window, code_dimension = map(int, code.shape)
    code = code.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(code).all():
        raise ValueError("code must contain only finite values.")

    full = _compile_chronological_level(window, code_dimension, channels, depth)
    flat_indices = full.flat_indices
    if value_basis is None:
        value_basis = _canonical_value_basis(code, channels, depth)
    coordinate_matrix = value_basis.index_select(0, flat_indices)
    full_feature_count = len(flat_indices)
    # A formally invertible chart can still magnify rounding errors. Switch
    # to numerical word selection before losing half the working precision.
    rtol = math.sqrt(torch.finfo(code.dtype).eps) * full_feature_count
    if coordinate_matrix.shape[1] != full_feature_count or (
        int(torch.linalg.matrix_rank(coordinate_matrix, rtol=rtol))
        != full_feature_count
    ):
        raise _InadmissibleChart(
            "The offset code is outside the admissible projected-word chart."
        )
    reconstruction = torch.linalg.solve(coordinate_matrix.T, value_basis.T).T

    retained = full
    if selection is not None:
        retained = _compile_chronological_level(
            window, code_dimension, channels, depth, selection=selection
        )
        positions = torch.searchsorted(flat_indices, retained.flat_indices)
        reconstruction = reconstruction.index_select(1, positions)

    return _ChronologicalLevel(
        reconstruction_matrix=reconstruction,
        flat_indices=retained.flat_indices,
        temporal_indices=retained.temporal_indices,
        channel_indices=retained.channel_indices,
        descent_mask=retained.descent_mask,
        window=window,
        code_dimension=code_dimension,
        channels=channels,
        depth=depth,
        full_feature_count=full_feature_count,
        selection=effective_selection,
    )


def _decode_flat_words(
    flat_indices: Tensor,
    width: int,
    code_dim: int,
    depth: int,
) -> tuple[Tensor, Tensor]:
    temporal_rows = []
    channel_rows = []
    for flat_index in flat_indices.tolist():
        letters = []
        remainder = int(flat_index)
        for power in reversed(range(depth)):
            divisor = width**power
            letters.append(remainder // divisor)
            remainder %= divisor
        temporal_rows.append(tuple(letter % code_dim for letter in letters))
        channel_rows.append(tuple(letter // code_dim for letter in letters))
    return (
        torch.tensor(temporal_rows, dtype=torch.long).reshape(-1, depth),
        torch.tensor(channel_rows, dtype=torch.long).reshape(-1, depth),
    )


def _dynamic_signature_basis(
    code: Tensor,
    in_channels: int,
    depth: int,
    rank_tolerance: float | None,
    value_basis: Tensor,
) -> _ChronologicalLevel:
    """Build a deterministic tensor-word chart outside the Pascal chart."""
    kernel_size, code_dim = map(int, code.shape)
    width = code_dim * in_channels
    row_subspace, column_subspace, _ = _rank_revealing_subspaces(
        value_basis, rank_tolerance
    )
    source_rank = row_subspace.shape[1]
    if source_rank < value_basis.shape[1]:
        # Preserve the ordered column convention for truncated charts.
        columns = _ordered_independent_rows(
            column_subspace, range(value_basis.shape[1])
        )
        value_basis = value_basis[:, columns]

    row_weights = []
    for flat_index in range(width**depth if source_rank else 0):
        remainder = flat_index
        weight = 0
        for power in reversed(range(depth)):
            divisor = width**power
            letter = remainder // divisor
            remainder %= divisor
            weight += letter % code_dim
        row_weights.append(weight)
    ordered_rows = sorted(
        range(len(row_weights)),
        key=lambda index: (row_weights[index], index),
    )
    pivot_rows = _ordered_independent_rows(
        row_subspace,
        ordered_rows,
    )
    flat_indices = torch.tensor(pivot_rows, dtype=torch.long)
    coordinate_matrix = value_basis.index_select(0, flat_indices)
    reconstruction = torch.linalg.solve(coordinate_matrix.T, value_basis.T).T
    temporal, channels = _decode_flat_words(
        flat_indices,
        width=width,
        code_dim=code_dim,
        depth=depth,
    )
    return _ChronologicalLevel(
        reconstruction_matrix=reconstruction,
        flat_indices=flat_indices,
        temporal_indices=temporal,
        channel_indices=channels,
        descent_mask=channels[:, :-1] > channels[:, 1:],
        window=kernel_size,
        code_dimension=code_dim,
        channels=in_channels,
        depth=depth,
        full_feature_count=source_rank,
    )


def _build_signature_source_basis(
    code: Tensor,
    in_channels: int,
    depth: int,
    rank_tolerance: float | None,
    *,
    value_basis: Tensor | None = None,
) -> _ChronologicalLevel:
    if value_basis is None:
        value_basis = next(_value_bases(code, in_channels, (depth,), rank_tolerance))
    if rank_tolerance is None and value_basis.shape[1] == generic_scalar_dimension(
        code.shape[0], code.shape[1], in_channels, depth
    ):
        try:
            return _build_chronological_level(
                code,
                channels=in_channels,
                depth=depth,
                value_basis=value_basis,
            )
        except _InadmissibleChart:
            pass
    return _dynamic_signature_basis(
        code,
        in_channels=in_channels,
        depth=depth,
        rank_tolerance=rank_tolerance,
        value_basis=value_basis,
    )


def _compile_chronological_levels(
    window: int,
    code_dimension: int,
    channels: int,
    depths: tuple[int, ...],
    *,
    selection: WordSelection | None = None,
) -> tuple[_ChronologicalLevel, ...]:
    """Compile requested levels using one admissible walk and no dense indices."""
    if selection is not None and not isinstance(selection, WordSelection):
        raise TypeError("selection must be a WordSelection.")
    if not depths or any(depth < 1 for depth in depths):
        raise ValueError("depths must be nonempty and positive.")
    counts = generic_scalar_dimensions(window, code_dimension, channels, max(depths))
    all_words = _admissible_words(
        window, code_dimension, channels, max(depths), selection=selection
    )
    levels = []
    for depth in depths:
        effective_selection = (selection or WordSelection())._for_depth(depth)
        words = all_words[depth - 1]
        letters = torch.tensor(words, dtype=torch.long).reshape(-1, depth)
        temporal, channel = letters % code_dimension, letters // code_dimension
        descents = channel[:, :-1] > channel[:, 1:]
        if selection is None and len(words) != counts[depth - 1]:
            raise RuntimeError("Admissible word count disagrees with the exact count.")
        levels.append(
            _ChronologicalLevel(
                reconstruction_matrix=None,
                flat_indices=None,
                temporal_indices=temporal,
                channel_indices=channel,
                descent_mask=descents,
                window=window,
                code_dimension=code_dimension,
                channels=channels,
                depth=depth,
                full_feature_count=counts[depth - 1],
                selection=effective_selection,
            )
        )
    return tuple(levels)


def _compile_chronological_level(
    window: int,
    code_dimension: int,
    channels: int,
    depth: int,
    *,
    selection: WordSelection | None = None,
) -> _ChronologicalLevel:
    """Compile one retained level without constructing a dense decoder."""
    return _compile_chronological_levels(
        window, code_dimension, channels, (depth,), selection=selection
    )[0]


def _evaluate_chronological_words(
    dxw: Tensor,
    code: Tensor,
    level: _ChronologicalLevel,
) -> Tensor:
    """Compatibility entry point using the shared word-program evaluator."""
    if dxw.ndim < 2 or tuple(dxw.shape[-2:]) != (level.window, level.channels):
        raise ValueError("Increment windows disagree with the compiled level.")
    program = _compile_word_program(level.words, level.code_dimension)
    return evaluate_word_program(dxw, code, program)


def _reconstruct_chronological_level(
    coordinates: Tensor,
    basis: _ChronologicalLevel,
) -> Tensor:
    """Decode retained words into the dense tensor-level layout.

    For a pruned basis this reconstructs the component obtained by setting
    omitted admissible coordinates to zero.
    """
    if coordinates.ndim < 1 or coordinates.shape[-1] != basis.feature_count:
        raise ValueError(f"Expected coordinates.shape[-1] == {basis.feature_count}.")
    if basis.reconstruction_matrix is None:
        raise ValueError("This chronological level has no dense decoder.")
    matrix = basis.reconstruction_matrix.to(
        device=coordinates.device,
        dtype=coordinates.dtype,
    )
    flat = coordinates @ matrix.T
    return flat.reshape(
        *coordinates.shape[:-1],
        *((basis.alphabet_width,) * basis.depth),
    )
