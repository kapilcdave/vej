"""Tests for exact discrete inversion and identifiability diagnostics."""

import numpy as np

from vej import LinearSoftmaxModel, MLPSystem1Model, SchemaSpec, invert, invert_detailed


def test_exact_inversion_recovers_discrete_json():
    schema = SchemaSpec.from_dict(
        {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "x-str-vocab": ["buy", "sell", "hold", "cancel"]},
                "priority": {"type": "integer", "minimum": 1, "maximum": 4},
                "dry_run": {"type": "boolean"},
            },
            "required": ["intent", "priority", "dry_run"],
        }
    )
    model = MLPSystem1Model.random(vocab_size=16, hidden_dim=32, seed=11, gain=3.0)
    true_json = {"intent": "sell", "priority": 3, "dry_run": False}
    probs = model.predict_probs(true_json)

    res = invert_detailed(probs, model=model, schema=schema, method="exact")
    assert res.method == "exact"
    assert res.converged
    assert res.reconstructed == true_json
    assert res.kl_divergence < 1e-9
    assert res.ambiguity_gap > 1e-4


def test_exact_inversion_mdl_tie_breaking_on_constant_model():
    schema = SchemaSpec.from_dict(
        {
            "type": "object",
            "properties": {
                "a": {"type": "boolean"},
                "b": {"type": "boolean"},
            },
        }
    )
    # A constant forward model makes all JSONs equally likely -> non-identifiable!
    const_model = lambda _obj: np.array([0.25, 0.25, 0.25, 0.25])
    res = invert_detailed([0.25, 0.25, 0.25, 0.25], model=const_model, schema=schema, method="exact")
    assert res.kl_divergence < 1e-12
    # MDL prior picks the simplest JSON (empty object {}), and ambiguity_gap is tiny.
    assert res.reconstructed == {}
    assert res.ambiguity_gap < 1e-3


def test_readme_usage_contract():
    model = LinearSoftmaxModel.random(vocab_size=16, seed=99, scale=3.0)
    probs = model.predict_probs({"action": "buy", "enabled": True})
    # Default invert(probabilities) returns a valid JSON dict without requiring extra args.
    reconstructed = invert(probs, budget=200)
    assert isinstance(reconstructed, dict)
