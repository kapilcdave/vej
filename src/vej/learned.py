"""Learned multi-head neural inverse model: probabilities -> input JSON."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vej.distributions import ProbabilityInput, normalize_probabilities, shannon_entropy
from vej.json_space import JsonValue, SchemaSpec

INTENT_VOCAB = ("buy", "sell", "hold", "cancel", "hedge", "rebalance")
MODE_VOCAB = ("auto", "fast", "safe", "aggressive")
PRIORITY_VALUES = (1, 2, 3, 4, 5)

DEFAULT_INVERSE_SCHEMA = SchemaSpec.from_dict(
    {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "x-str-vocab": list(INTENT_VOCAB)},
            "mode": {"type": "string", "x-str-vocab": list(MODE_VOCAB)},
            "enabled": {"type": "boolean"},
            "priority": {"type": "integer", "minimum": 1, "maximum": 5},
            "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
            "threshold": {"type": "number", "minimum": -2.0, "maximum": 2.0},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": [
            "intent",
            "mode",
            "enabled",
            "priority",
            "temperature",
            "threshold",
            "confidence",
        ],
    }
)

_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "vej_inverse_v1.npz"


def _softmax_batch(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def align_prob_dim(p: np.ndarray, target_dim: int = 16) -> np.ndarray:
    """Pad or bin-pool a probability vector to `target_dim` on the simplex."""
    if p.size == target_dim:
        return p
    if p.size < target_dim:
        out = np.zeros(target_dim, dtype=np.float64)
        out[: p.size] = p
        return out
    # Bin-pool larger vectors down to target_dim while preserving mass.
    bins = np.array_split(p, target_dim)
    out = np.array([float(b.sum()) for b in bins], dtype=np.float64)
    total = float(out.sum())
    return out / total if total > 0 else np.full(target_dim, 1.0 / target_dim)


def featurize_probs(probs: np.ndarray, *, prob_dim: int = 16) -> np.ndarray:
    """Extract [p, log(p)/10, entropy, max(p)] features from a batch or single vector."""
    single = probs.ndim == 1
    batch = probs[None, :] if single else probs
    n = batch.shape[0]
    aligned = np.vstack([align_prob_dim(batch[i], prob_dim) for i in range(n)])
    log_p = np.log(np.maximum(aligned, 1e-6)) / 10.0
    ent = np.array([shannon_entropy(aligned[i]) / np.log(prob_dim) for i in range(n)])[:, None]
    peak = np.max(aligned, axis=1, keepdims=True)
    feats = np.hstack([aligned, log_p, ent, peak])
    return feats[0] if single else feats


@dataclass
class LearnedInverseModel:
    """Multi-head tanh-MLP trained to directly invert probabilities into structured JSON."""

    prob_dim: int
    mean: np.ndarray
    std: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray
    w_intent: np.ndarray
    b_intent: np.ndarray
    w_mode: np.ndarray
    b_mode: np.ndarray
    w_enabled: np.ndarray
    b_enabled: np.ndarray
    w_priority: np.ndarray
    b_priority: np.ndarray
    w_cont: np.ndarray
    b_cont: np.ndarray

    @classmethod
    def init_random(cls, *, prob_dim: int = 16, h1: int = 128, h2: int = 64, seed: int = 0) -> LearnedInverseModel:
        rng = np.random.default_rng(seed)
        in_dim = prob_dim * 2 + 2

        def _glorot(fan_in: int, fan_out: int) -> np.ndarray:
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            return rng.normal(0.0, scale, size=(fan_in, fan_out))

        return cls(
            prob_dim=prob_dim,
            mean=np.zeros(in_dim, dtype=np.float64),
            std=np.ones(in_dim, dtype=np.float64),
            w1=_glorot(in_dim, h1),
            b1=np.zeros(h1, dtype=np.float64),
            w2=_glorot(h1, h1),
            b2=np.zeros(h1, dtype=np.float64),
            w3=_glorot(h1, h2),
            b3=np.zeros(h2, dtype=np.float64),
            w_intent=_glorot(h2, len(INTENT_VOCAB)),
            b_intent=np.zeros(len(INTENT_VOCAB), dtype=np.float64),
            w_mode=_glorot(h2, len(MODE_VOCAB)),
            b_mode=np.zeros(len(MODE_VOCAB), dtype=np.float64),
            w_enabled=_glorot(h2, 1),
            b_enabled=np.zeros(1, dtype=np.float64),
            w_priority=_glorot(h2, len(PRIORITY_VALUES)),
            b_priority=np.zeros(len(PRIORITY_VALUES), dtype=np.float64),
            w_cont=_glorot(h2, 3),
            b_cont=np.zeros(3, dtype=np.float64),
        )

    def _param_names(self) -> tuple[str, ...]:
        return (
            "w1", "b1", "w2", "b2", "w3", "b3",
            "w_intent", "b_intent", "w_mode", "b_mode",
            "w_enabled", "b_enabled", "w_priority", "b_priority",
            "w_cont", "b_cont",
        )

    def forward_batch(self, x_raw: np.ndarray) -> dict[str, np.ndarray]:
        x = (x_raw - self.mean) / self.std
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            z1 = x @ self.w1 + self.b1
            a1 = np.tanh(z1)
            z2 = a1 @ self.w2 + self.b2
            a2 = np.tanh(z2) + a1  # residual connection
            z3 = a2 @ self.w3 + self.b3
            a3 = np.tanh(z3)

            logits_intent = a3 @ self.w_intent + self.b_intent
            logits_mode = a3 @ self.w_mode + self.b_mode
            logit_enabled = a3 @ self.w_enabled + self.b_enabled
            logits_priority = a3 @ self.w_priority + self.b_priority
            cont_unit = _sigmoid(a3 @ self.w_cont + self.b_cont)

        return {
            "x": x,
            "a1": a1,
            "z2_tanh": np.tanh(z2),
            "a2": a2,
            "a3": a3,
            "p_intent": _softmax_batch(logits_intent),
            "p_mode": _softmax_batch(logits_mode),
            "p_enabled": _sigmoid(logit_enabled),
            "p_priority": _softmax_batch(logits_priority),
            "cont_unit": cont_unit,
        }

    def predict(self, probabilities: ProbabilityInput) -> JsonValue:
        """Predict the input JSON directly from output probabilities in one forward pass."""
        p, _ = normalize_probabilities(probabilities)
        feats = featurize_probs(p, prob_dim=self.prob_dim)[None, :]
        out = self.forward_batch(feats)

        intent_idx = int(np.argmax(out["p_intent"][0]))
        mode_idx = int(np.argmax(out["p_mode"][0]))
        enabled = bool(out["p_enabled"][0, 0] >= 0.5)
        priority_idx = int(np.argmax(out["p_priority"][0]))

        u_temp, u_thresh, u_conf = out["cont_unit"][0]
        temperature = float(round(u_temp * 2.0, 4))
        threshold = float(round(u_thresh * 4.0 - 2.0, 4))
        confidence = float(round(u_conf, 4))

        return {
            "intent": INTENT_VOCAB[intent_idx],
            "mode": MODE_VOCAB[mode_idx],
            "enabled": enabled,
            "priority": PRIORITY_VALUES[priority_idx],
            "temperature": temperature,
            "threshold": threshold,
            "confidence": confidence,
        }

    def save(self, path: str | Path = _WEIGHTS_PATH) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "prob_dim": np.array([self.prob_dim], dtype=np.int64),
            "mean": self.mean,
            "std": self.std,
        }
        for name in self._param_names():
            arrays[name] = getattr(self, name)
        np.savez_compressed(p, **arrays)
        return p

    @classmethod
    def load(cls, path: str | Path = _WEIGHTS_PATH) -> LearnedInverseModel:
        data = np.load(Path(path))
        return cls(
            prob_dim=int(data["prob_dim"][0]),
            mean=data["mean"],
            std=data["std"],
            w1=data["w1"],
            b1=data["b1"],
            w2=data["w2"],
            b2=data["b2"],
            w3=data["w3"],
            b3=data["b3"],
            w_intent=data["w_intent"],
            b_intent=data["b_intent"],
            w_mode=data["w_mode"],
            b_mode=data["b_mode"],
            w_enabled=data["w_enabled"],
            b_enabled=data["b_enabled"],
            w_priority=data["w_priority"],
            b_priority=data["b_priority"],
            w_cont=data["w_cont"],
            b_cont=data["b_cont"],
        )


def encode_targets(jsons: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Encode a list of schema-conforming JSON dicts into training target arrays."""
    intent_map = {v: i for i, v in enumerate(INTENT_VOCAB)}
    mode_map = {v: i for i, v in enumerate(MODE_VOCAB)}
    prio_map = {v: i for i, v in enumerate(PRIORITY_VALUES)}

    n = len(jsons)
    y_intent = np.zeros(n, dtype=np.int64)
    y_mode = np.zeros(n, dtype=np.int64)
    y_enabled = np.zeros((n, 1), dtype=np.float64)
    y_priority = np.zeros(n, dtype=np.int64)
    y_cont = np.zeros((n, 3), dtype=np.float64)

    for i, obj in enumerate(jsons):
        y_intent[i] = intent_map[obj["intent"]]
        y_mode[i] = mode_map[obj["mode"]]
        y_enabled[i, 0] = 1.0 if obj["enabled"] else 0.0
        y_priority[i] = prio_map[int(obj["priority"])]
        y_cont[i, 0] = np.clip(float(obj["temperature"]) / 2.0, 0.0, 1.0)
        y_cont[i, 1] = np.clip((float(obj["threshold"]) + 2.0) / 4.0, 0.0, 1.0)
        y_cont[i, 2] = np.clip(float(obj["confidence"]), 0.0, 1.0)

    return {
        "intent": y_intent,
        "mode": y_mode,
        "enabled": y_enabled,
        "priority": y_priority,
        "cont": y_cont,
    }


def load_pretrained_inverse_model() -> LearnedInverseModel:
    """Load the bundled pretrained inverse model weights."""
    if not _WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Pretrained inverse weights not found at {_WEIGHTS_PATH}. "
            "Run `python3 scripts/train_inverse_model.py` to generate them."
        )
    return LearnedInverseModel.load(_WEIGHTS_PATH)
