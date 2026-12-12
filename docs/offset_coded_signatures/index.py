# %% [markdown]
# # Offset-coded signatures
#
# Start with `OffsetCode`, `LocalRealization`, and `LocalFeatures` to turn a
# path into local features that retain relative position inside each window.
# Choose the construction by the information you need, then choose its
# evaluation algorithm separately.
#
# ## Choose a construction
#
# | Need | Construction | Public module |
# | --- | --- | --- |
# | Ordinary path signatures or logsignatures | `signature`, `log_signature` | `tensorsig.classical.signatures` |
# | Ordinary sliding logsignatures after path lifts | `nn.Sequential(..., WindowedLogSignature(...))` | `tensorsig.augmentations`, `tensorsig.classical.windows` |
# | Relative offset information in local signatures | `LocalRealization(code, ...).signature()` | `offset_coded_signatures.codes`, `.plans` |
# | Minimal local primitive coordinates | `LocalRealization(code, ...).log_signature()` | `offset_coded_signatures.plans` |
# | Primitive features with structural relations | `.log_signature(quotient=LieQuotient(...))` | `offset_coded_signatures.quotients` |
# | Scalar polynomials in physical increments | `compile_polynomial(...)` | `offset_coded_signatures.plans` |
# | A trainable head on any of these local plans | `LocalLinear(plan, out_features=...)` | `offset_coded_signatures.layers` |
#
# Paths have shape `(batch, points, channels)`. Offset-coded window sizes and
# strides count **increments**: a window of size 3 uses 4 consecutive points.
# Classical `window_size` instead counts **points**. All windows are valid
# windows, without padding.
#
# ## Compile once, evaluate many paths

# %%
import torch

from tensorsig.augmentations import CausalFIRAugmentation, PairwiseProductAugmentation
from tensorsig.classical.windows import WindowedLogSignature, windowed_log_signature
from tensorsig.offset_coded_signatures.codes import OffsetCode
from tensorsig.offset_coded_signatures.layers import LocalFeatures, LocalLinear
from tensorsig.offset_coded_signatures.plans import LocalRealization
from tensorsig.offset_coded_signatures.quotients import (
    LieQuotient,
    ProjectedAlphabet,
    TemporalDegree,
    compile_lie_quotient,
)
from tensorsig.offset_coded_signatures.windows import (
    WindowLogSignature,
    increment_windows,
)

path = torch.tensor(
    [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0], [2.0, 0.0], [3.0, 0.0]]],
    dtype=torch.float64,
)
code = OffsetCode.pascal(window=3, dimension=2, dtype=path.dtype)
realization = LocalRealization(code, channels=2, max_depth=2)
plan = realization.signature()
features = LocalFeatures(plan)
values = features(path)

assert values.shape == (1, 3, plan.feature_count)
torch.testing.assert_close(
    values,
    plan.evaluate(increment_windows(path, size=3)),
)
head = LocalLinear(plan, out_features=4)
assert head(path).shape == (1, 3, 4)

# %% [markdown]
# A plan describes the compiled coordinates; a layer applies them to sliding
# windows. Reuse plans and layers rather than compiling them in `forward`.
# Fixed code matrices become module buffers, and trainable matrices become
# parameters. Move layers and input tensors to matching dtypes and devices with
# the usual PyTorch `.to(...)` operation.
#
# `OffsetCode.constant(window)` forgets relative offset, `pascal(window,
# dimension)` retains a chosen chronological code, and `identity(window)` keeps
# every physical offset. `AlphabetMap` additionally allows channel mixing;
# currently it supports dense signature plans.
#
# The default signature coordinates use a chronological chart where supported.
# Request `coordinates="dense"` for ordinary tensor coordinates. Inspect
# `plan.feature_count`, `plan.level_dimensions`, and `plan.is_lossless` when
# choosing a chart or a coordinate selection. `WordSelection` and
# `ChronologicalFiltration` restrict coordinates; `LieQuotient` changes the
# represented algebra. They are distinct choices.
#
# ## Evaluate chronological words
#
# A chronological plan has two independent-window kernels. With
# `backend="sparse"`, each prefix uses one parent index and a final letter.
# For a segment $x$ and previous state $s$, start with the empty coordinate
# $H_k(\varnothing)=s(\varnothing)$ and work down from the maximum degree.
# The update $H_k(wa)=s(wa)+H_{k+1}(w)x_a/k$ gives a suffix of length $j$
# its exponential weight $1/j!$ in $H_1$. Rolling removal uses the mirrored
# tree and the negative outgoing segment.
#
# With `backend="dense"`, the plan computes complete tensor levels and
# gathers the same coordinates. This can be faster when most words are
# needed. Dense evaluation requires space for the ambient levels. The
# default `auto` keeps pruned subsets sparse and can choose dense evaluation
# for complete structural charts. The same choices apply to `contract`,
# `LocalFeatures` and `LocalLinear`.

# %%
windows = increment_windows(path, size=code.window)
torch.testing.assert_close(
    plan.evaluate(windows, backend="sparse"),
    plan.evaluate(windows, backend="dense"),
)

# %% [markdown]
# ## Compile a fixed matrix code
#
# For an arbitrary fixed code, a later offset can add a direction after
# several repeated or zero rows. The compiler retains the earliest rows
# that increase the span of each suffix. A channel descent advances to the
# next offset before selecting another row. Each skipped row is a combination
# of earlier pivots, and those earlier offsets allow all its continuations.
#
# By default, the compiler orthogonalizes the ordered pivots to keep products
# of nearly parallel rows well scaled. An explicit `rank_tolerance` applies
# an absolute cutoff to the unscaled global matrix. A coarse cutoff can discard
# real directions. Inspect `plan.chart_margin` and compare reconstruction with
# dense evaluation when conditioning matters. The numerical compiler limits
# each float64 value matrix to 2²⁵ entries (256 MiB), plus solver workspace.
# Structural Pascal signature plans avoid this matrix entirely.

# %%
bins = OffsetCode(torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=path.dtype))
bin_plan = LocalRealization(bins, channels=1, max_depth=3).signature()
assert bin_plan.level_dimensions == (2, 3, 4)

# %% [markdown]
# ## Compose path augmentations
#
# Path lifts belong to `tensorsig.augmentations` and can precede classical or
# offset-coded features. Use ordinary `nn.Sequential` to specify their order.
# Each lift receives the full path before windows are extracted. When a lift
# changes the number of channels, use its `out_channels` to configure the next
# lift or an offset-coded `LocalRealization`.

# %%
fir = CausalFIRAugmentation(in_channels=2, num_filters=1, max_lag=1)
products = PairwiseProductAugmentation(in_channels=fir.out_channels)
pipeline = torch.nn.Sequential(
    fir,
    products,
    WindowedLogSignature(depth=2, window_size=4),
).to(dtype=path.dtype)
lifted_values = pipeline(path)

assert lifted_values.shape[:2] == (1, 3)
torch.testing.assert_close(
    lifted_values,
    windowed_log_signature(products(fir(path)), depth=2, window_size=4, hop_size=1),
)

# %% [markdown]
# This replaces the former `CausalWindowedLogSignature` wrapper. The pipeline
# is causal only when its preceding lifts are causal; the window transform
# itself does not make that guarantee for arbitrary modules.
#
# ## Advanced runtime and offline analysis
#
# Use `windows.WindowLogSignature` when you already have a `LieQuotientPlan`
# and need explicit independent, tiled, rolling, or scan algorithms. It consumes
# **increments**, and returns the abstract quotient coordinates. In contrast,
# `LocalFeatures` consumes **path points** and returns its plan's local chart.
# These coordinate systems need not have the same dimension.

# %%
quotient_plan = compile_lie_quotient(
    LieQuotient(TemporalDegree(1)),
    ProjectedAlphabet.newton(code_dim=2, in_channels=2),
    max_depth=2,
)
runtime = WindowLogSignature(quotient_plan, window=3)
quotient_values = runtime(path.diff(dim=1), algorithm="direct")
assert quotient_values.shape == (1, 3, quotient_plan.dimension)
torch.testing.assert_close(
    runtime(path.diff(dim=1), algorithm="tiled"), quotient_values
)

# %% [markdown]
# `WindowLogSignature` generates raw Pascal codes for a certified projected
# alphabet. Its default is different from `OffsetCode.pascal`, which
# orthonormalizes by default. Do not compare coordinates from different codes
# without the corresponding basis conversion.
#
# `algorithm="tiled"` reuses prefixes and suffixes of adjacent tiles for
# overlapping windows. It supports the built-in raw Pascal code and
# Pascal-shift-invariant quotients through depth three. Set `chunk_windows`
# to limit the windows evaluated together.
#
# | Advanced task | Module |
# | --- | --- |
# | Choose or inspect a window evaluation policy | `windows` |
# | Work directly with selected tensor-log states | `active_word_log` |
# | Work directly with FIFO/scan transport programs | `rolling_logsignature` |
# | Inspect proved binary Pascal ranks | `pascal_rank` |
# | Build exact offline Pascal rank witnesses | `pascal_certificate` |
# | Run exact offline graph-block queries | `graph_queries` |
#
# The last three modules provide mathematical diagnostics and certificates;
# they are not alternative PyTorch feature layers. Modules beginning with `_`
# and implementation helpers are not user entry points.
#
# Shared low-level operations live outside this package:
# `tensorsig.tensor_ops.series.signature_levels_from_increments` accepts
# arbitrary leading batch axes, and `tensorsig.algebra.eulerian` provides the
# common homogeneous Eulerian projection.
#
# See the [offset-coded API reference](../api/offset-coded-signatures/index.md)
# for plan options, quotient rules, and the limits of individual backends.
