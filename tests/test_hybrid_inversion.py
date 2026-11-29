"""Tests for hybrid SA/beam + continuous Powell numeric polish inversion."""

from vej import (
    AmortizedInverter,
    LinearSoftmaxModel,
    MLPSystem1Model,
    SchemaSpec,
    invert,
    invert_detailed,
)


def test_hybrid_inversion_recovers_structure_and_continuous_floats():
    schema = SchemaSpec.from_dict(
        {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "x-str-vocab": ["buy", "sell", "hold"]},
                "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "threshold": {"type": "number", "minimum": -2.0, "maximum": 2.0},
                "enabled": {"type": "boolean"},
            },
            "required": ["intent", "temperature", "threshold", "enabled"],
        }
    )
    model = MLPSystem1Model.random(vocab_size=24, hidden_dim=48, seed=123, gain=3.0)
    true_json = {
        "intent": "buy",
        "temperature": 0.73,
        "threshold": -1.15,
        "enabled": True,
    }
    probs = model.predict_probs(true_json)

    res = invert_detailed(probs, model=model, schema=schema, budget=1500, seed=7)
    assert res.converged
    assert res.kl_divergence < 1e-4
    assert res.reconstructed["intent"] == "buy"
    assert res.reconstructed["enabled"] is True
    assert abs(res.reconstructed["temperature"] - 0.73) < 0.05
    assert abs(res.reconstructed["threshold"] - (-1.15)) < 0.05
    assert res.diagnostics["numeric_sensitivity"] is not None


def test_sparse_topk_mapping_inversion():
    vocab = tuple(f"tok_{i}" for i in range(16))
    model = LinearSoftmaxModel.random(vocab_size=16, seed=5, scale=3.0, vocab=vocab)
    schema = SchemaSpec.from_dict(
        {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "x-str-vocab": ["fast", "auto", "low"]},
                "count": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["mode", "count"],
        }
    )
    true_json = {"mode": "fast", "count": 4}
    full_probs = model.predict_probs(true_json)
    # Provide only top-6 observed token probabilities as a sparse dict.
    top_indices = full_probs.argsort()[-6:]
    sparse_probs = {vocab[i]: float(full_probs[i]) for i in top_indices}

    reconstructed = invert(sparse_probs, model=model, schema=schema, method="exact")
    assert reconstructed == true_json


def test_amortized_warm_starter_improves_or_matches_inversion():
    schema = SchemaSpec.from_dict(
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "x-str-vocab": ["buy", "sell", "none"]},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "count": {"type": "integer", "minimum": 0, "maximum": 5},
            },
            "required": ["action", "confidence", "count"],
        }
    )
    model = MLPSystem1Model.random(vocab_size=20, hidden_dim=32, seed=42, gain=2.5)
    warm = AmortizedInverter(model=model, schema=schema).fit(n_samples=128, seed=1)

    true_json = {"action": "sell", "confidence": 0.82, "count": 3}
    probs = model.predict_probs(true_json)
    res = invert_detailed(probs, model=model, schema=schema, budget=800, warm_starter=warm, seed=0)
    assert res.converged
    assert res.kl_divergence < 1e-3
    assert res.reconstructed["action"] == "sell"
