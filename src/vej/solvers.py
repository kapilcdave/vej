"""Rigorous inversion solvers: exact enumeration, grammar-guided SA/beam, and continuous polish."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

from vej.distributions import (
    js_divergence,
    kl_divergence,
    l1_error,
    max_abs_error,
    shannon_entropy,
)
from vej.json_space import (
    JsonValue,
    SchemaSpec,
    apply_numeric_leaves,
    canonicalize_json,
    clone_json,
    extract_numeric_leaves,
    mdl_complexity,
)
from vej.models import AmortizedInverter, ForwardModel


@dataclass
class InversionCandidate:
    """A single candidate JSON reconstruction and its fit metrics."""

    json: JsonValue
    canonical: str
    objective: float
    kl_divergence: float
    js_divergence: float
    l1_error: float
    max_abs_error: float
    complexity: float


@dataclass
class InversionResult:
    """Full diagnostic result from `invert_detailed`."""

    reconstructed: JsonValue
    kl_divergence: float
    js_divergence: float
    l1_error: float
    max_abs_error: float
    objective: float
    ambiguity_gap: float
    candidates: list[InversionCandidate]
    evaluations: int
    converged: bool
    method: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


class _ObjectiveEvaluator:
    """Memoized evaluator for J(x) = D_KL(p_obs || f(x)) + prior_weight * R(x)."""

    def __init__(
        self,
        model: ForwardModel,
        target: np.ndarray,
        mask: np.ndarray | None,
        *,
        prior_weight: float = 1e-4,
    ) -> None:
        self.model = model
        self.target = target
        self.mask = mask
        self.prior_weight = prior_weight
        self.cache: dict[str, InversionCandidate] = {}
        self.evaluations: int = 0
        self.cache_hits: int = 0

    def evaluate(self, obj: JsonValue) -> InversionCandidate:
        canon = canonicalize_json(obj)
        cached = self.cache.get(canon)
        if cached is not None:
            self.cache_hits += 1
            return cached

        self.evaluations += 1
        pred = self.model.predict_probs(obj)
        kl = kl_divergence(self.target, pred, self.mask)
        js = js_divergence(self.target, pred, self.mask)
        l1 = l1_error(self.target, pred, self.mask)
        linf = max_abs_error(self.target, pred, self.mask)
        comp = mdl_complexity(obj)
        obj_val = kl + self.prior_weight * comp

        cand = InversionCandidate(
            json=clone_json(obj),
            canonical=canon,
            objective=obj_val,
            kl_divergence=kl,
            js_divergence=js,
            l1_error=l1,
            max_abs_error=linf,
            complexity=comp,
        )
        self.cache[canon] = cand
        return cand

    def top_candidates(self, k: int = 5) -> list[InversionCandidate]:
        return sorted(self.cache.values(), key=lambda c: (c.objective, c.kl_divergence, c.complexity))[:k]


def _polish_numeric_leaves(
    candidate: InversionCandidate,
    evaluator: _ObjectiveEvaluator,
    schema: SchemaSpec,
    *,
    max_evals: int = 250,
) -> InversionCandidate:
    """Refine continuous numeric leaves of `candidate` using bounded Powell optimization."""
    leaves = extract_numeric_leaves(candidate.json, schema)
    float_indices = [i for i, leaf in enumerate(leaves) if not leaf.is_int]
    if not float_indices:
        return candidate

    base_vals = np.array([leaf.value for leaf in leaves], dtype=np.float64)
    x0 = np.array([leaves[i].value for i in float_indices], dtype=np.float64)
    bounds = [(leaves[i].minimum, leaves[i].maximum) for i in float_indices]

    best = candidate
    eval_budget = [0]

    def _loss(x: np.ndarray) -> float:
        if eval_budget[0] >= max_evals:
            return best.objective
        eval_budget[0] += 1
        full = base_vals.copy()
        for idx, val in zip(float_indices, x):
            lo, hi = leaves[idx].minimum, leaves[idx].maximum
            full[idx] = float(np.clip(val, lo, hi))
        trial_obj = apply_numeric_leaves(candidate.json, leaves, full)
        res = evaluator.evaluate(trial_obj)
        return res.objective

    opt = minimize(
        _loss,
        x0,
        method="Powell",
        bounds=bounds,
        options={"maxfev": max_evals, "ftol": 1e-8, "xtol": 1e-6},
    )
    full = base_vals.copy()
    for idx, val in zip(float_indices, opt.x):
        lo, hi = leaves[idx].minimum, leaves[idx].maximum
        full[idx] = float(np.clip(val, lo, hi))
    polished_obj = apply_numeric_leaves(candidate.json, leaves, full)
    polished = evaluator.evaluate(polished_obj)
    return polished if polished.objective < best.objective else best


def _estimate_numeric_sensitivity(
    obj: JsonValue,
    model: ForwardModel,
    schema: SchemaSpec,
    *,
    eps: float = 1e-3,
) -> float | None:
    """Estimate Frobenius norm of finite-difference Jacobian dp/d(numeric_leaves)."""
    leaves = extract_numeric_leaves(obj, schema)
    float_indices = [i for i, leaf in enumerate(leaves) if not leaf.is_int]
    if not float_indices:
        return None
    p0 = model.predict_probs(obj)
    base_vals = np.array([leaf.value for leaf in leaves], dtype=np.float64)
    sq_norm = 0.0
    for i in float_indices:
        perturbed = base_vals.copy()
        step = min(eps, max(1e-5, 0.01 * (leaves[i].maximum - leaves[i].minimum)))
        if perturbed[i] + step <= leaves[i].maximum:
            perturbed[i] += step
        else:
            perturbed[i] -= step
            step = -step
        p1 = model.predict_probs(apply_numeric_leaves(obj, leaves, perturbed))
        dp = (p1 - p0) / abs(step)
        sq_norm += float(np.sum(dp * dp))
    return float(np.sqrt(sq_norm))


def solve_exact(
    target: np.ndarray,
    mask: np.ndarray | None,
    model: ForwardModel,
    schema: SchemaSpec,
    *,
    prior_weight: float = 1e-4,
    tol: float = 1e-3,
    max_candidates: int = 5000,
    top_k: int = 5,
) -> InversionResult:
    """Exact exhaustive inversion over a finite discrete schema."""
    candidates_json = schema.enumerate_finite(max_candidates=max_candidates)
    evaluator = _ObjectiveEvaluator(model, target, mask, prior_weight=prior_weight)
    for obj in candidates_json:
        evaluator.evaluate(obj)

    ranked = evaluator.top_candidates(k=max(2, top_k))
    best = ranked[0]
    gap = (ranked[1].objective - best.objective) if len(ranked) > 1 else float("inf")
    return InversionResult(
        reconstructed=best.json,
        kl_divergence=best.kl_divergence,
        js_divergence=best.js_divergence,
        l1_error=best.l1_error,
        max_abs_error=best.max_abs_error,
        objective=best.objective,
        ambiguity_gap=gap,
        candidates=ranked[:top_k],
        evaluations=evaluator.evaluations,
        converged=best.kl_divergence <= tol,
        method="exact",
        diagnostics={
            "target_entropy": shannon_entropy(target),
            "space_size": len(candidates_json),
            "cache_hits": evaluator.cache_hits,
        },
    )


def solve_search(
    target: np.ndarray,
    mask: np.ndarray | None,
    model: ForwardModel,
    schema: SchemaSpec,
    *,
    prior_weight: float = 1e-4,
    tol: float = 1e-3,
    budget: int = 1200,
    beam_width: int = 12,
    n_chains: int = 4,
    seed: int = 0,
    top_k: int = 5,
    warm_starter: AmortizedInverter | None = None,
    initial_guess: JsonValue | None = None,
) -> InversionResult:
    """Grammar-guided beam + simulated annealing search with continuous numeric polish."""
    rng = np.random.default_rng(seed)
    evaluator = _ObjectiveEvaluator(model, target, mask, prior_weight=prior_weight)

    seeds: list[JsonValue] = []
    if initial_guess is not None:
        seeds.append(initial_guess)
    if warm_starter is not None:
        seeds.extend(warm_starter.propose(target, top_k=max(4, beam_width // 2), mask=mask))

    init_samples = max(beam_width * 2, 24)
    for _ in range(init_samples):
        seeds.append(schema.sample(rng))

    evaluated_seeds = [evaluator.evaluate(s) for s in seeds]
    evaluated_seeds.sort(key=lambda c: c.objective)
    chains = evaluated_seeds[:n_chains]
    while len(chains) < n_chains:
        chains.append(evaluated_seeds[0])

    best = evaluated_seeds[0]
    search_budget = max(100, int(budget * 0.75))
    t_start = 0.25
    t_end = 1e-4

    step = 0
    while evaluator.evaluations < search_budget and best.kl_divergence > tol * 0.05:
        frac = min(1.0, evaluator.evaluations / max(1, search_budget))
        temp = t_start * ((t_end / t_start) ** frac)

        for c_idx in range(n_chains):
            if evaluator.evaluations >= search_budget:
                break
            cur = chains[c_idx]
            # Mix local mutations with occasional beam-restart jumps.
            if rng.random() < 0.08:
                beam = evaluator.top_candidates(k=beam_width)
                base = beam[int(rng.integers(0, len(beam)))]
            else:
                base = cur

            proposal_json = schema.mutate(base.json, rng)
            prop = evaluator.evaluate(proposal_json)

            delta = prop.objective - cur.objective
            if delta <= 0.0 or rng.random() < float(np.exp(-delta / max(temp, 1e-9))):
                chains[c_idx] = prop
            if prop.objective < best.objective:
                best = prop
        step += 1

    # Continuous numeric leaf polish on the top distinct structures.
    polish_budget = max(50, budget - evaluator.evaluations)
    top_structures = evaluator.top_candidates(k=min(3, beam_width))
    per_struct = max(40, polish_budget // max(1, len(top_structures)))
    for cand in top_structures:
        if evaluator.evaluations >= budget:
            break
        polished = _polish_numeric_leaves(cand, evaluator, schema, max_evals=per_struct)
        if polished.objective < best.objective:
            best = polished

    ranked = evaluator.top_candidates(k=max(2, top_k))
    best = ranked[0]
    gap = (ranked[1].objective - best.objective) if len(ranked) > 1 else float("inf")
    sensitivity = _estimate_numeric_sensitivity(best.json, model, schema)

    return InversionResult(
        reconstructed=best.json,
        kl_divergence=best.kl_divergence,
        js_divergence=best.js_divergence,
        l1_error=best.l1_error,
        max_abs_error=best.max_abs_error,
        objective=best.objective,
        ambiguity_gap=gap,
        candidates=ranked[:top_k],
        evaluations=evaluator.evaluations,
        converged=best.kl_divergence <= tol,
        method="hybrid",
        diagnostics={
            "target_entropy": shannon_entropy(target),
            "sa_steps": step,
            "cache_hits": evaluator.cache_hits,
            "numeric_sensitivity": sensitivity,
        },
    )
