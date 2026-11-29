"""Tests for the trained multi-head neural inverse model."""

import numpy as np

from vej import (
    DEFAULT_INVERSE_SCHEMA,
    DefaultSystem1Model,
    invert,
    invert_detailed,
    kl_divergence,
    load_pretrained_inverse_model,
)


def test_pretrained_inverse_model_accuracy_and_roundtrip():
    fwd = DefaultSystem1Model()
    inv = load_pretrained_inverse_model()
    rng = np.random.default_rng(999)

    exact_discrete = 0
    kls = []
    n_trials = 50
    for _ in range(n_trials):
        true_json = DEFAULT_INVERSE_SCHEMA.sample(rng)
        p_obs = fwd.predict_probs(true_json)
        pred = inv.predict(p_obs)
        if (
            pred["intent"] == true_json["intent"]
            and pred["mode"] == true_json["mode"]
            and pred["enabled"] == true_json["enabled"]
            and pred["priority"] == true_json["priority"]
        ):
            exact_discrete += 1
        p_hat = fwd.predict_probs(pred)
        kls.append(kl_divergence(p_obs, p_hat))

    assert exact_discrete / n_trials >= 0.96
    assert float(np.mean(kls)) < 0.005


def test_default_invert_uses_learned_model():
    fwd = DefaultSystem1Model()
    true_json = {
        "intent": "hedge",
        "mode": "safe",
        "enabled": False,
        "priority": 2,
        "temperature": 1.1,
        "threshold": 0.45,
        "confidence": 0.65,
    }
    probs = fwd.predict_probs(true_json)

    res = invert_detailed(probs)
    assert res.method == "learned"
    assert res.evaluations == 1
    assert res.reconstructed["intent"] == "hedge"
    assert res.reconstructed["mode"] == "safe"
    assert res.reconstructed["enabled"] is False
    assert res.reconstructed["priority"] == 2

    # Top-level invert(probs) returns the predicted dict directly.
    direct = invert(probs)
    assert direct == res.reconstructed
