"""Tests for the Jev System-1 HTTP client and answer flattening."""

import os

import numpy as np
import pytest

from vej import JevForwardModel, SchemaSpec, flatten_jev_answers, invert_detailed


def test_flatten_jev_answers_normalizes_joint_distribution():
    answers = {
        "intent": {
            "type": "choice",
            "choice": "buy",
            "confidence": 0.95,
            "probabilities": {"buy": 0.9, "sell": 0.1},
        },
        "enabled": {
            "type": "noul",
            "noul": 0.8,
        },
    }
    vec, labels = flatten_jev_answers(answers)
    assert labels == ("enabled:true", "enabled:false", "intent:buy", "intent:sell")
    assert np.isclose(vec.sum(), 1.0)
    assert np.allclose(vec, [0.4, 0.1, 0.45, 0.05])


@pytest.mark.skipif(not os.environ.get("JEV_API_KEY"), reason="JEV_API_KEY not set")
def test_live_jev_roundtrip_inversion():
    questions = {
        "intent": {
            "type": "choice",
            "instructions": "What trading action is requested?",
            "criteria": {
                "buy": "The state indicates buying.",
                "sell": "The state indicates selling.",
            },
        },
        "enabled": {
            "type": "noul",
            "instructions": "Is the strategy enabled?",
            "criteria": {"true": "Enabled is true.", "false": "Enabled is false."},
        },
    }
    jev = JevForwardModel(questions=questions)
    schema = SchemaSpec.from_dict(
        {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "x-str-vocab": ["buy", "sell"]},
                "enabled": {"type": "boolean"},
            },
            "required": ["intent", "enabled"],
        }
    )
    true_json = {"intent": "sell", "enabled": True}
    obs_probs = jev.predict_probs(true_json)
    jev._cache.clear()

    res = invert_detailed(obs_probs, model=jev, schema=schema, method="exact", tol=1e-2)
    assert res.converged
    assert res.reconstructed == true_json
