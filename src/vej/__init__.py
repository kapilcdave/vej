"""vej: jev backwards.

Rigorous inverse system-1 inference from output probability distributions to input JSON.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence, Union

from vej.distributions import (
    ProbabilityInput,
    js_divergence,
    kl_divergence,
    l1_error,
    max_abs_error,
    normalize_probabilities,
    shannon_entropy,
)
from vej.json_space import (
    JsonValue,
    SchemaSpec,
    canonicalize_json,
    mdl_complexity,
)
from vej.jev_client import JevForwardModel, flatten_jev_answers
from vej.learned import (
    DEFAULT_INVERSE_SCHEMA,
    LearnedInverseModel,
    load_pretrained_inverse_model,
)
from vej.models import (
    AmortizedInverter,
    CallableForwardModel,
    DefaultSystem1Model,
    ForwardModel,
    LinearSoftmaxModel,
    MLPSystem1Model,
    featurize_json,
)
from vej.solvers import (
    InversionCandidate,
    InversionResult,
    solve_exact,
    solve_search,
)

__version__ = "0.1.0"

_DEFAULT_MODEL: ForwardModel | None = None
_PRETRAINED_INVERSE: LearnedInverseModel | None = None


def get_pretrained_inverse_model() -> LearnedInverseModel:
    """Return the cached pretrained neural inverse model."""
    global _PRETRAINED_INVERSE
    if _PRETRAINED_INVERSE is None:
        _PRETRAINED_INVERSE = load_pretrained_inverse_model()
    return _PRETRAINED_INVERSE


def get_default_model() -> ForwardModel:
    """Return the process-wide default System-1 forward model."""
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = DefaultSystem1Model()
    return _DEFAULT_MODEL


def set_default_model(model: ForwardModel | Callable[[JsonValue], ProbabilityInput]) -> None:
    """Set the process-wide default System-1 forward model."""
    global _DEFAULT_MODEL
    _DEFAULT_MODEL = _coerce_model(model)


def _coerce_model(
    model: ForwardModel | Callable[[JsonValue], ProbabilityInput] | None,
) -> ForwardModel:
    if model is None:
        return get_default_model()
    if isinstance(model, ForwardModel):
        return model
    if callable(model):
        return CallableForwardModel(model)
    raise TypeError(f"Expected a ForwardModel or callable, got {type(model).__name__}")


def _coerce_schema(schema: SchemaSpec | Mapping[str, Any] | None) -> SchemaSpec:
    if schema is None:
        return SchemaSpec()
    if isinstance(schema, SchemaSpec):
        return schema
    if isinstance(schema, Mapping):
        return SchemaSpec.from_dict(dict(schema))
    raise TypeError(f"Expected a SchemaSpec or dict, got {type(schema).__name__}")


def invert_detailed(
    probabilities: ProbabilityInput,
    *,
    model: ForwardModel | Callable[[JsonValue], ProbabilityInput] | None = None,
    schema: SchemaSpec | Mapping[str, Any] | None = None,
    method: str = "auto",
    prior_weight: float = 1e-4,
    tol: float = 1e-3,
    budget: int = 1200,
    seed: int = 0,
    top_k: int = 5,
    warm_starter: AmortizedInverter | None = None,
    initial_guess: JsonValue | None = None,
) -> InversionResult:
    """Invert output probabilities to reconstruct the most likely input JSON with diagnostics."""
    fwd = _coerce_model(model)
    spec = _coerce_schema(schema)
    target, mask = normalize_probabilities(probabilities, vocab=getattr(fwd, "vocab", None))

    if method == "learned" or (method == "auto" and model is None and schema is None):
        inv_model = get_pretrained_inverse_model()
        pred_json = inv_model.predict(probabilities)
        pred_probs = fwd.predict_probs(pred_json)
        kl = kl_divergence(target, pred_probs, mask)
        js = js_divergence(target, pred_probs, mask)
        l1 = l1_error(target, pred_probs, mask)
        linf = max_abs_error(target, pred_probs, mask)
        comp = mdl_complexity(pred_json)
        cand = InversionCandidate(
            json=pred_json,
            canonical=canonicalize_json(pred_json),
            objective=kl + prior_weight * comp,
            kl_divergence=kl,
            js_divergence=js,
            l1_error=l1,
            max_abs_error=linf,
            complexity=comp,
        )
        return InversionResult(
            reconstructed=pred_json,
            kl_divergence=kl,
            js_divergence=js,
            l1_error=l1,
            max_abs_error=linf,
            objective=cand.objective,
            ambiguity_gap=float("inf"),
            candidates=[cand],
            evaluations=1,
            converged=kl <= tol,
            method="learned",
            diagnostics={"target_entropy": shannon_entropy(target)},
        )

    if method == "exact":
        return solve_exact(
            target,
            mask,
            fwd,
            spec,
            prior_weight=prior_weight,
            tol=tol,
            top_k=top_k,
        )

    if method == "auto":
        try:
            return solve_exact(
                target,
                mask,
                fwd,
                spec,
                prior_weight=prior_weight,
                tol=tol,
                max_candidates=2000,
                top_k=top_k,
            )
        except ValueError:
            pass
    elif method not in ("search", "hybrid"):
        raise ValueError(f"Unknown inversion method {method!r}; expected 'auto', 'exact', or 'search'.")

    return solve_search(
        target,
        mask,
        fwd,
        spec,
        prior_weight=prior_weight,
        tol=tol,
        budget=budget,
        seed=seed,
        top_k=top_k,
        warm_starter=warm_starter,
        initial_guess=initial_guess,
    )


def invert(
    probabilities: ProbabilityInput,
    *,
    model: ForwardModel | Callable[[JsonValue], ProbabilityInput] | None = None,
    schema: SchemaSpec | Mapping[str, Any] | None = None,
    method: str = "auto",
    prior_weight: float = 1e-4,
    tol: float = 1e-3,
    budget: int = 1200,
    seed: int = 0,
    warm_starter: AmortizedInverter | None = None,
    initial_guess: JsonValue | None = None,
) -> JsonValue:
    """Invert output probabilities from `jev` to reconstruct the input JSON."""
    result = invert_detailed(
        probabilities,
        model=model,
        schema=schema,
        method=method,
        prior_weight=prior_weight,
        tol=tol,
        budget=budget,
        seed=seed,
        warm_starter=warm_starter,
        initial_guess=initial_guess,
    )
    return result.reconstructed


__all__ = [
    "AmortizedInverter",
    "CallableForwardModel",
    "DEFAULT_INVERSE_SCHEMA",
    "DefaultSystem1Model",
    "ForwardModel",
    "InversionCandidate",
    "InversionResult",
    "JevForwardModel",
    "LearnedInverseModel",
    "LinearSoftmaxModel",
    "MLPSystem1Model",
    "ProbabilityInput",
    "SchemaSpec",
    "__version__",
    "canonicalize_json",
    "featurize_json",
    "flatten_jev_answers",
    "get_default_model",
    "get_pretrained_inverse_model",
    "invert",
    "invert_detailed",
    "js_divergence",
    "kl_divergence",
    "l1_error",
    "load_pretrained_inverse_model",
    "max_abs_error",
    "mdl_complexity",
    "normalize_probabilities",
    "set_default_model",
    "shannon_entropy",
]
