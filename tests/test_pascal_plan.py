"""Public integration contracts for compact Pascal signature plans."""

import pytest
import torch

from tensorsig.offset_coded_signatures.codes import OffsetCode
from tensorsig.offset_coded_signatures.coordinates import WordSelection
from tensorsig.offset_coded_signatures.plans import LocalRealization


@pytest.mark.parametrize("orthonormal", [False, True])
@pytest.mark.parametrize("coordinates", ["chronological", "dense", "numerical"])
def test_requested_words_match_dense_values_and_vjps(orthonormal, coordinates):
    torch.manual_seed(381)
    code = OffsetCode.pascal(3, 2, orthonormal=orthonormal, dtype=torch.float64)
    if coordinates == "numerical":
        code = OffsetCode(code.matrix)
    realization = LocalRealization(code, channels=2, max_depth=3)
    plan = realization.signature(
        coordinates="dense" if coordinates == "dense" else "chronological"
    )
    dense = realization.signature(coordinates="dense")
    windows = torch.randn(2, 4, 3, 2, dtype=torch.float64, requires_grad=True)
    reference_windows = windows.detach().requires_grad_()
    words = torch.tensor([[3, 3, 2], [1, 3, 1], [0, 0, 0], [3, 3, 2]])
    actual = plan.reconstruct_words(plan.evaluate(windows), words)
    flat = words @ torch.tensor([16, 4, 1])
    expected = dense.evaluate(reference_windows)[
        ..., dense.level_slices[2]
    ].index_select(-1, flat)
    weights = torch.randn_like(actual)
    actual_vjp = torch.autograd.grad(actual, windows, weights)[0]
    expected_vjp = torch.autograd.grad(expected, reference_windows, weights)[0]
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(actual_vjp, expected_vjp, atol=1e-10, rtol=1e-9)


def test_partial_chart_lookup_and_per_level_reconstruction():
    code = OffsetCode.pascal(3, 2, dtype=torch.float64)
    realization = LocalRealization(code, channels=2, max_depth=3)
    plan = realization.signature(selection=WordSelection(max_complexity=1))
    features = torch.randn(
        2, plan.feature_count, dtype=torch.float64, requires_grad=True
    )
    words = plan.word_indices[-1][[1, 0, 1]]
    actual = plan.reconstruct_words(features, words)
    torch.testing.assert_close(
        actual, features[..., plan.level_slices[-1]][..., [1, 0, 1]]
    )
    with pytest.raises(ValueError, match="complete chart"):
        plan.reconstruct_words(features, torch.tensor([[3, 3, 2]]))
    with pytest.raises(ValueError, match="lossless"):
        plan.reconstruct(features)
    empty = plan.reconstruct_words(features, torch.empty((0, 3), dtype=torch.long))
    assert empty.shape == (2, 0)
    torch.testing.assert_close(
        torch.autograd.grad(empty.sum(), features)[0], torch.zeros_like(features)
    )


@pytest.mark.parametrize(
    "words, message",
    [
        (torch.tensor([[0.0, 1.0]]), "integer"),
        (torch.tensor([0, 1]), "integer"),
        (torch.tensor([[0, -1]]), "alphabet"),
        (torch.tensor([[0, 4]]), "alphabet"),
        (torch.tensor([[0]]), "depth"),
        (torch.empty((1, 0), dtype=torch.long), "depth"),
    ],
)
def test_requested_word_validation(words, message):
    plan = LocalRealization(OffsetCode.pascal(3, 2), 2, 3).signature(depths=(2, 3))
    with pytest.raises(ValueError, match=message):
        plan.reconstruct_words(torch.zeros(plan.feature_count), words)


def test_shared_program_counts_prefixes_once_and_high_depth_has_no_ambient_indices():
    plan = LocalRealization(OffsetCode.pascal(3, 2), 2, 3).signature()
    assert plan.level_dimensions == (4, 15, 44)
    assert plan.state_count == 64
    high = LocalRealization(
        OffsetCode.pascal(1, 1, orthonormal=False), 2, 64
    ).signature(depths=(64,))
    assert high.feature_count == 65
    assert high.state_count == sum(range(1, 66))
    features = torch.randn(2, 65, dtype=torch.float64)
    selected = high.word_indices[0][[0, 64, 0]]
    torch.testing.assert_close(
        high.reconstruct_words(features, selected), features[:, [0, 64, 0]]
    )
    omitted = torch.tensor([[1, 0] * 32])
    decoded = high.reconstruct_words(features, omitted)
    torch.testing.assert_close(decoded[:, 0], features[:, 32])
    with pytest.raises(OverflowError, match="int64"):
        high.reconstruct(features)


def test_structural_operations_do_not_use_numerical_decoder(monkeypatch):
    import tensorsig.offset_coded_signatures.plans as plans
    import tensorsig.offset_coded_signatures._charts.chronological as words_module

    def forbidden(*args, **kwargs):
        raise AssertionError("ambient decoder construction")

    monkeypatch.setattr(plans, "_build_chronological_level", forbidden)
    monkeypatch.setattr(words_module, "_canonical_value_basis", forbidden)
    plan = LocalRealization(
        OffsetCode.pascal(3, 2, dtype=torch.float64), 2, 3
    ).signature()
    features = plan.evaluate(torch.ones(1, 1, 3, 2, dtype=torch.float64))
    assert not plan._decoder_cache
    decoded = plan.reconstruct_words(features, torch.tensor([[3, 3, 2]]))
    assert torch.isfinite(decoded).all()


def test_sparse_selection_prunes_before_materializing_an_ambient_chart():
    # All 2**64 words are admissible, but only the all-zero word is requested.
    code = OffsetCode.pascal(128, 2, orthonormal=False, dtype=torch.float64)
    plan = LocalRealization(code, 1, 64).signature(
        selection=WordSelection(max_complexity=0), depths=(64,)
    )
    assert plan.level_dimensions == (1,)
    assert plan.state_count == 65
    assert not plan.is_lossless
    windows = torch.zeros(1, 1, 128, 1, dtype=torch.float64)
    assert plan.evaluate(windows).item() == 0
    assert plan._levels[0]._flat_indices is None
    with pytest.raises(OverflowError, match="int64"):
        plan.evaluate(windows, backend="dense")


@pytest.mark.parametrize("backend", ["auto", "sparse", "dense", "vectorized"])
def test_signature_backend_preserves_selection_layers_and_gradients(backend):
    from tensorsig.offset_coded_signatures.layers import LocalFeatures
    from tensorsig.offset_coded_signatures.windows import increment_windows

    realization = LocalRealization(OffsetCode.pascal(4, 2, dtype=torch.float64), 2, 4)
    selection = WordSelection(
        max_complexity=3,
        max_temporal_degree=2,
        max_channel_descents=1,
        descent_sets=((2,), (1, 3)),
    )
    plan = realization.signature(selection=selection, depths=(2, 4))
    assert plan.level_dimensions[0] == 0
    generator = torch.Generator().manual_seed(318)
    path = torch.randn(
        2, 7, 2, generator=generator, dtype=torch.float64, requires_grad=True
    )
    x = increment_windows(path, 4)
    y = LocalFeatures(plan, backend=backend)(path)
    expected = plan.evaluate(x, backend="sparse")
    weight = torch.randn(
        2, plan.feature_count, generator=generator, dtype=torch.float64
    )
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), path)[0],
        torch.autograd.grad(expected.sum(), path)[0],
    )
    if backend != "vectorized":
        torch.testing.assert_close(
            plan.contract(x, weight, backend=backend), expected @ weight.T
        )


def test_automatic_backend_keeps_pruned_outputs_sparse():
    code = OffsetCode.pascal(5, 2, dtype=torch.float64)
    realization = LocalRealization(code, 2, 2)
    x = torch.ones(2, 1, 5, 2, dtype=torch.float64)
    full = realization.signature()
    subset = realization.signature(selection=WordSelection(max_complexity=1))
    torch.testing.assert_close(full.evaluate(x), full.evaluate(x, backend="dense"))
    assert not full._program_cache
    subset.evaluate(x)
    assert subset._program_cache and subset._levels[1]._flat_indices is None
    with pytest.raises(ValueError, match="chronological"):
        realization.signature(coordinates="dense").evaluate(x, backend="sparse")
    with pytest.raises(ValueError, match="backend"):
        full.evaluate(x, backend="other")


def test_pruned_constant_layer_avoids_dense_sliding_kernel(monkeypatch):
    from tensorsig.offset_coded_signatures import layers

    def forbidden(*args, **kwargs):
        raise AssertionError("Materialized the ambient tensor for a sparse selection.")

    monkeypatch.setattr(layers, "windowed_signature", forbidden)
    plan = LocalRealization(OffsetCode.constant(4), 3, 4).signature(
        selection=WordSelection(max_channel_descents=0)
    )
    path = torch.arange(18, dtype=plan.matrix.dtype).reshape(1, 6, 3)
    torch.testing.assert_close(
        layers.LocalFeatures(plan)(path),
        layers.LocalFeatures(plan, backend="sparse")(path),
    )


@pytest.mark.parametrize("backend", ["sparse", "dense"])
def test_compiled_gathers_support_training_after_inference_warmup(backend):
    plan = LocalRealization(OffsetCode.pascal(5, 2), 2, 3).signature(
        selection=WordSelection(max_complexity=1)
    )
    x = torch.ones(1, 2, 5, 2, requires_grad=True)
    with torch.inference_mode():
        frozen = plan.evaluate(x, backend=backend)
    y = plan.evaluate(x, backend=backend)
    torch.testing.assert_close(y, frozen)
    (gradient,) = torch.autograd.grad(y.sum(), x)
    assert torch.isfinite(gradient).all()
