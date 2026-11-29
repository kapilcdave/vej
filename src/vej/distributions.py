"""Probability distribution validation, alignment, and information-theoretic divergences."""

from __future__ import annotations

from typing import Mapping, Sequence, Union
import warnings

import numpy as np

ProbabilityInput = Union[Sequence[float], np.ndarray, Mapping[str, float]]

_EPS = 1e-12


def normalize_probabilities(
    probs: ProbabilityInput,
    *,
    vocab: Sequence[str] | None = None,
    atol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate and normalize a probability vector or sparse token-probability mapping.

    Returns:
        (p, mask):
            p: 1D float64 array on the simplex (sums to 1.0).
            mask: Optional boolean mask of observed tokens when `probs` is a sparse
                mapping over a larger `vocab`. If `None`, all entries are observed.
    """
    if isinstance(probs, Mapping):
        if not probs:
            raise ValueError("Probability mapping must not be empty.")
        if vocab is None:
            keys = sorted(probs.keys())
            vec = np.array([float(probs[k]) for k in keys], dtype=np.float64)
            mask = None
        else:
            vocab_index = {tok: idx for idx, tok in enumerate(vocab)}
            unknown = [k for k in probs if k not in vocab_index]
            if unknown:
                raise ValueError(f"Unknown token(s) in probability mapping: {unknown[:5]}")
            vec = np.zeros(len(vocab), dtype=np.float64)
            mask = np.zeros(len(vocab), dtype=bool)
            for k, v in probs.items():
                idx = vocab_index[k]
                vec[idx] = float(v)
                mask[idx] = True
            # If only a top-k subset was provided and sums to < 1, normalize over
            # the full vector only if sum is close to 1; otherwise treat mask as
            # observed support and renormalize on the observed slice.
            if mask.all():
                mask = None
    else:
        vec = np.asarray(probs, dtype=np.float64)
        if vec.ndim != 1 or vec.size == 0:
            raise ValueError("Probability input must be a non-empty 1D sequence or mapping.")
        if vocab is not None and vec.size != len(vocab):
            raise ValueError(
                f"Probability vector length ({vec.size}) does not match model vocab size ({len(vocab)})."
            )
        mask = None

    if not np.all(np.isfinite(vec)):
        raise ValueError("Probability values must be finite.")
    if np.any(vec < -1e-9):
        raise ValueError("Probability values must be non-negative.")
    vec = np.maximum(vec, 0.0)

    total = float(vec.sum())
    if total <= 0.0:
        raise ValueError("Probability vector must have positive total mass.")

    if mask is None and abs(total - 1.0) > atol:
        warnings.warn(
            f"Probability vector sums to {total:.6f} (expected 1.0); renormalizing.",
            RuntimeWarning,
            stacklevel=2,
        )

    if mask is None:
        vec = vec / total
    else:
        # For sparse top-k observations, keep observed probabilities normalized
        # if they exceed 1, or leave relative weights intact if <= 1.
        obs_sum = float(vec[mask].sum())
        if obs_sum > 1.0 + atol:
            vec = vec / obs_sum
    return vec, mask


def kl_divergence(p: np.ndarray, q: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Compute forward KL divergence D_KL(p || q) = sum_i p_i log(p_i / q_i)."""
    if mask is not None:
        p_sub = p[mask]
        q_sub = q[mask]
        p_sum = float(p_sub.sum())
        q_sum = float(q_sub.sum())
        if p_sum <= 0.0 or q_sum <= 0.0:
            return float("inf")
        p_norm = p_sub / p_sum
        q_norm = np.maximum(q_sub / q_sum, _EPS)
        nz = p_norm > 0.0
        return float(np.sum(p_norm[nz] * np.log(p_norm[nz] / q_norm[nz])))

    q_safe = np.maximum(q, _EPS)
    nz = p > 0.0
    return float(np.sum(p[nz] * np.log(p[nz] / q_safe[nz])))


def js_divergence(p: np.ndarray, q: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Compute Jensen-Shannon divergence JSD(p || q) in [0, ln(2)]."""
    if mask is not None:
        p_sub = p[mask]
        q_sub = q[mask]
        p_sum = float(p_sub.sum())
        q_sum = float(q_sub.sum())
        if p_sum <= 0.0 or q_sum <= 0.0:
            return float(np.log(2.0))
        p_norm = p_sub / p_sum
        q_norm = q_sub / q_sum
    else:
        p_norm = p
        q_norm = q

    m = 0.5 * (p_norm + q_norm)
    return 0.5 * (kl_divergence(p_norm, m) + kl_divergence(q_norm, m))


def l1_error(p: np.ndarray, q: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Compute L1 distance ||p - q||_1 (twice Total Variation distance)."""
    if mask is not None:
        return float(np.sum(np.abs(p[mask] - q[mask])))
    return float(np.sum(np.abs(p - q)))


def max_abs_error(p: np.ndarray, q: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Compute L_inf distance max_i |p_i - q_i|."""
    if mask is not None:
        return float(np.max(np.abs(p[mask] - q[mask])))
    return float(np.max(np.abs(p - q)))


def shannon_entropy(p: np.ndarray) -> float:
    """Compute Shannon entropy H(p) in nats."""
    nz = p > 0.0
    return float(-np.sum(p[nz] * np.log(p[nz])))
