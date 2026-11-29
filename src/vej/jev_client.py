"""Live HTTP client & ForwardModel adapter for TypeSafe AI's Jev System-1 API."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from vej.json_space import JsonValue, canonicalize_json

DEFAULT_JEV_URL = "https://api.typesafe.ai/v1/systemone"


def flatten_jev_answers(answers: dict[str, Any], question_order: list[str] | None = None) -> tuple[np.ndarray, tuple[str, ...]]:
    """Flatten Jev `answers` into a normalized 1D probability vector and token labels."""
    keys = question_order if question_order is not None else sorted(answers.keys())
    probs: list[float] = []
    labels: list[str] = []

    for qname in keys:
        ans = answers[qname]
        qtype = ans.get("type")
        if qtype == "noul":
            p_true = float(ans["noul"])
            probs.extend([p_true, max(0.0, 1.0 - p_true)])
            labels.extend([f"{qname}:true", f"{qname}:false"])
        elif qtype in ("choice", "score"):
            dist = ans.get("probabilities", {})
            for opt in sorted(dist.keys()):
                probs.append(max(0.0, float(dist[opt])))
                labels.append(f"{qname}:{opt}")
        else:
            raise ValueError(f"Unsupported Jev answer type {qtype!r} for question {qname!r}.")

    vec = np.asarray(probs, dtype=np.float64)
    total = float(vec.sum())
    if total <= 0.0:
        raise ValueError("Jev returned zero total probability mass.")
    return vec / total, tuple(labels)


@dataclass
class JevForwardModel:
    """ForwardModel wrapping TypeSafe AI's live Jev `/v1/systemone` endpoint.

    Reads the API key from `api_key` or the `JEV_API_KEY` environment variable.
    """

    questions: dict[str, Any]
    model: str = "jev-latest"
    api_key: str | None = None
    base_url: str = DEFAULT_JEV_URL
    timeout: float = 15.0
    vocab: tuple[str, ...] | None = field(default=None, init=False)
    _cache: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)

    def _resolve_key(self) -> str:
        key = self.api_key or os.environ.get("JEV_API_KEY")
        if not key:
            raise ValueError("Jev API key required: pass `api_key=...` or set JEV_API_KEY.")
        return key

    def query(self, state: JsonValue) -> dict[str, Any]:
        """Call POST /v1/systemone and return the raw parsed JSON response."""
        payload = {
            "model": self.model,
            "state": state,
            "questions": self.questions,
        }
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._resolve_key()}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Jev API error HTTP {exc.code}: {body}") from exc

    def predict_probs(self, json_obj: JsonValue) -> np.ndarray:
        """Query Jev (with canonical memoization) and return a flattened simplex vector."""
        canon = canonicalize_json(json_obj)
        cached = self._cache.get(canon)
        if cached is not None:
            return cached

        resp = self.query(json_obj)
        vec, labels = flatten_jev_answers(resp["answers"], sorted(self.questions.keys()))
        if self.vocab is None:
            self.vocab = labels
        self._cache[canon] = vec
        return vec

    def __call__(self, json_obj: JsonValue) -> np.ndarray:
        return self.predict_probs(json_obj)
