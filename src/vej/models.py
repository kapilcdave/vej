"""System-1 forward model interfaces, reference models, and amortized warm-starter."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from vej.distributions import ProbabilityInput, normalize_probabilities
from vej.json_space import JsonValue, SchemaSpec, canonicalize_json


def _stable_hash_bucket(text: str, dim: int) -> tuple[int, float]:
    """Deterministic feature hashing into [0, dim) with +/-1 sign."""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    bucket = raw % dim
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return bucket, sign


def featurize_json(obj: JsonValue, *, dim: int = 128) -> np.ndarray:
    """Map an arbitrary JSON value to a deterministic feature vector in R^dim."""
    vec = np.zeros(dim, dtype=np.float64)

    def _walk(node: JsonValue, path: str) -> None:
        if node is None:
            b, s = _stable_hash_bucket(f"{path}:null", dim)
            vec[b] += s
        elif isinstance(node, bool):
            b, s = _stable_hash_bucket(f"{path}:bool={node}", dim)
            vec[b] += s * 1.5
        elif isinstance(node, (int, float)):
            val = float(node)
            b_pres, s_pres = _stable_hash_bucket(f"{path}:num_present", dim)
            vec[b_pres] += s_pres * 0.5
            b_lin, s_lin = _stable_hash_bucket(f"{path}:num_lin", dim)
            vec[b_lin] += s_lin * np.tanh(val / 3.0)
            b_sq, s_sq = _stable_hash_bucket(f"{path}:num_sq", dim)
            vec[b_sq] += s_sq * np.tanh((val * val) / 10.0)
        elif isinstance(node, str):
            b, s = _stable_hash_bucket(f"{path}:str={node}", dim)
            vec[b] += s * 1.5
            b_len, s_len = _stable_hash_bucket(f"{path}:strlen", dim)
            vec[b_len] += s_len * min(len(node) / 16.0, 1.0)
        elif isinstance(node, list):
            b_len, s_len = _stable_hash_bucket(f"{path}:list_len={len(node)}", dim)
            vec[b_len] += s_len
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, dict):
            b_cnt, s_cnt = _stable_hash_bucket(f"{path}:obj_keys={len(node)}", dim)
            vec[b_cnt] += s_cnt * 0.5
            for k in sorted(node.keys()):
                b_k, s_k = _stable_hash_bucket(f"{path}.{k}:key", dim)
                vec[b_k] += s_k * 0.8
                _walk(node[k], f"{path}.{k}")

    _walk(obj, "$")
    return vec


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


@runtime_checkable
class ForwardModel(Protocol):
    """Protocol for a System-1 forward model (e.g. `jev`: JSON -> probabilities)."""

    vocab: tuple[str, ...] | None

    def predict_probs(self, json_obj: JsonValue) -> np.ndarray:
        """Return a 1D probability vector on the simplex for `json_obj`."""
        ...


@dataclass
class LinearSoftmaxModel:
    """Deterministic linear-softmax System-1 model: p = softmax(W @ phi(x) + b)."""

    weight: np.ndarray  # shape (V, D)
    bias: np.ndarray    # shape (V,)
    vocab: tuple[str, ...] | None = None
    feature_dim: int = 128

    @classmethod
    def random(
        cls,
        *,
        vocab_size: int = 16,
        feature_dim: int = 128,
        seed: int = 42,
        scale: float = 2.0,
        vocab: tuple[str, ...] | None = None,
    ) -> LinearSoftmaxModel:
        rng = np.random.default_rng(seed)
        weight = rng.normal(0.0, scale / np.sqrt(feature_dim), size=(vocab_size, feature_dim))
        bias = rng.normal(0.0, 0.2, size=(vocab_size,))
        if vocab is None:
            vocab = tuple(f"tok_{i}" for i in range(vocab_size))
        return cls(weight=weight, bias=bias, vocab=vocab, feature_dim=feature_dim)

    def predict_logits(self, json_obj: JsonValue) -> np.ndarray:
        phi = featurize_json(json_obj, dim=self.feature_dim)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return self.weight @ phi + self.bias

    def predict_probs(self, json_obj: JsonValue) -> np.ndarray:
        return softmax(self.predict_logits(json_obj))

    def __call__(self, json_obj: JsonValue) -> np.ndarray:
        return self.predict_probs(json_obj)


@dataclass
class MLPSystem1Model:
    """Nonlinear 2-layer tanh-MLP + softmax System-1 model."""

    w1: np.ndarray  # (H, D)
    b1: np.ndarray  # (H,)
    w2: np.ndarray  # (V, H)
    b2: np.ndarray  # (V,)
    vocab: tuple[str, ...] | None = None
    feature_dim: int = 128

    @classmethod
    def random(
        cls,
        *,
        vocab_size: int = 16,
        hidden_dim: int = 48,
        feature_dim: int = 128,
        seed: int = 7,
        gain: float = 2.5,
        vocab: tuple[str, ...] | None = None,
    ) -> MLPSystem1Model:
        rng = np.random.default_rng(seed)
        w1 = rng.normal(0.0, gain / np.sqrt(feature_dim), size=(hidden_dim, feature_dim))
        b1 = rng.normal(0.0, 0.25, size=(hidden_dim,))
        w2 = rng.normal(0.0, gain / np.sqrt(hidden_dim), size=(vocab_size, hidden_dim))
        b2 = rng.normal(0.0, 0.2, size=(vocab_size,))
        if vocab is None:
            vocab = tuple(f"tok_{i}" for i in range(vocab_size))
        return cls(w1=w1, b1=b1, w2=w2, b2=b2, vocab=vocab, feature_dim=feature_dim)

    def predict_logits(self, json_obj: JsonValue) -> np.ndarray:
        phi = featurize_json(json_obj, dim=self.feature_dim)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            h = np.tanh(self.w1 @ phi + self.b1)
            return self.w2 @ h + self.b2

    def predict_probs(self, json_obj: JsonValue) -> np.ndarray:
        return softmax(self.predict_logits(json_obj))

    def __call__(self, json_obj: JsonValue) -> np.ndarray:
        return self.predict_probs(json_obj)


class CallableForwardModel:
    """Adapter wrapping any user-supplied `jev` callable: fn(json_obj) -> probs."""

    def __init__(
        self,
        fn: Callable[[JsonValue], ProbabilityInput],
        *,
        vocab: Sequence[str] | None = None,
    ) -> None:
        self._fn = fn
        self.vocab = tuple(vocab) if vocab is not None else None

    def predict_probs(self, json_obj: JsonValue) -> np.ndarray:
        raw = self._fn(json_obj)
        vec, _ = normalize_probabilities(raw, vocab=self.vocab)
        return vec

    def __call__(self, json_obj: JsonValue) -> np.ndarray:
        return self.predict_probs(json_obj)


@dataclass
class AmortizedInverter:
    """Fast nearest-neighbor + ridge-feature warm-starter trained on (json, probs) pairs.

    Proposes top-K candidate JSONs from observed probabilities so the exact/search
    solver starts near the true basin of attraction.
    """

    model: ForwardModel
    schema: SchemaSpec
    samples_json: list[JsonValue] = field(default_factory=list)
    samples_probs: np.ndarray | None = None  # shape (N, V)

    def fit(self, *, n_samples: int = 256, seed: int = 0) -> AmortizedInverter:
        rng = np.random.default_rng(seed)
        seen: set[str] = set()
        jsons: list[JsonValue] = []
        probs_list: list[np.ndarray] = []

        attempts = 0
        max_attempts = n_samples * 5
        while len(jsons) < n_samples and attempts < max_attempts:
            attempts += 1
            candidate = self.schema.sample(rng)
            key = canonicalize_json(candidate)
            if key in seen:
                continue
            seen.add(key)
            p = self.model.predict_probs(candidate)
            jsons.append(candidate)
            probs_list.append(p)

        self.samples_json = jsons
        self.samples_probs = np.vstack(probs_list) if probs_list else np.empty((0, 0))
        return self

    def propose(self, target_probs: np.ndarray, *, top_k: int = 8, mask: np.ndarray | None = None) -> list[JsonValue]:
        if self.samples_probs is None or len(self.samples_json) == 0:
            return []
        if mask is not None:
            t = target_probs[mask]
            t = t / max(float(t.sum()), 1e-12)
            s = self.samples_probs[:, mask]
            s = s / np.maximum(s.sum(axis=1, keepdims=True), 1e-12)
        else:
            t = target_probs
            s = self.samples_probs

        # Cross-entropy score: -sum p_obs * log(q)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = -(np.log(np.maximum(s, 1e-12)) @ t)
        order = np.argsort(scores)[:top_k]
        return [self.samples_json[int(i)] for i in order]


def DefaultSystem1Model() -> MLPSystem1Model:
    """Default deterministic System-1 forward model used when `model=None`."""
    return MLPSystem1Model.random(vocab_size=16, hidden_dim=48, feature_dim=128, seed=2026, gain=2.5)
