"""Tests for probability validation, alignment, and information-theoretic divergences."""

import numpy as np
import pytest

from vej.distributions import (
    js_divergence,
    kl_divergence,
    l1_error,
    max_abs_error,
    normalize_probabilities,
    shannon_entropy,
)


def test_normalize_valid_vector():
    p, mask = normalize_probabilities([0.2, 0.3, 0.5])
    assert mask is None
    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(p, [0.2, 0.3, 0.5])


def test_normalize_warns_on_unnormalized_vector():
    with pytest.warns(RuntimeWarning):
        p, _ = normalize_probabilities([2.0, 2.0])
    assert np.allclose(p, [0.5, 0.5])


def test_normalize_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        normalize_probabilities([])
    with pytest.raises(ValueError):
        normalize_probabilities([-0.1, 1.1])
    with pytest.raises(ValueError):
        normalize_probabilities([0.0, 0.0])
    with pytest.raises(ValueError):
        normalize_probabilities([float("nan"), 1.0])


def test_sparse_mapping_with_vocab_mask():
    vocab = ("a", "b", "c", "d")
    p, mask = normalize_probabilities({"a": 0.6, "c": 0.2}, vocab=vocab)
    assert mask is not None
    assert mask.tolist() == [True, False, True, False]
    assert np.allclose(p, [0.6, 0.0, 0.2, 0.0])


def test_divergences_properties():
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.4, 0.4, 0.2])
    assert kl_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    assert kl_divergence(p, q) > 0.0
    assert 0.0 < js_divergence(p, q) <= np.log(2.0)
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p), abs=1e-12)
    assert l1_error(p, q) == pytest.approx(0.6)
    assert max_abs_error(p, q) == pytest.approx(0.3)
    assert shannon_entropy(np.array([1.0, 0.0])) == pytest.approx(0.0)
