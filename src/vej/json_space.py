"""Canonical JSON representation, MDL structural prior, SchemaSpec, and AST mutations."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
from typing import Any, Iterator, Sequence

import numpy as np

JsonPrimitive = Union_None_Bool_Int_Float_Str = Any
JsonValue = Any

DEFAULT_KEY_VOCAB = (
    "action",
    "amount",
    "category",
    "confidence",
    "count",
    "enabled",
    "id",
    "intent",
    "label",
    "mode",
    "name",
    "priority",
    "query",
    "score",
    "status",
    "temperature",
    "threshold",
    "type",
    "value",
    "weight",
)

DEFAULT_STR_VOCAB = (
    "auto",
    "buy",
    "default",
    "fast",
    "high",
    "low",
    "medium",
    "none",
    "sell",
    "true",
)


def canonicalize_json(obj: JsonValue) -> str:
    """Return a deterministic canonical JSON string for deduplication and hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def clone_json(obj: JsonValue) -> JsonValue:
    """Deep-copy a JSON-serializable structure."""
    if isinstance(obj, dict):
        return {k: clone_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone_json(v) for v in obj]
    return obj


def mdl_complexity(obj: JsonValue, *, depth: int = 0) -> float:
    """Minimum Description Length (MDL) structural complexity score R(x).

    Penalizes extra keys, nesting depth, long lists/strings, and high-precision floats
    to break ties in favor of the simplest valid JSON consistent with the observations.
    """
    if obj is None or isinstance(obj, bool):
        return 1.0 + 0.1 * depth
    if isinstance(obj, int):
        return 1.2 + 0.05 * len(str(abs(obj))) + 0.1 * depth
    if isinstance(obj, float):
        # Slightly penalize excessive decimal precision unless needed by the likelihood.
        return 1.4 + 0.02 * len(f"{obj:.4g}") + 0.1 * depth
    if isinstance(obj, str):
        return 1.3 + 0.05 * len(obj) + 0.1 * depth
    if isinstance(obj, list):
        return 1.5 + 0.2 * len(obj) + sum(mdl_complexity(v, depth=depth + 1) for v in obj)
    if isinstance(obj, dict):
        return (
            1.5
            + 0.3 * len(obj)
            + sum(0.2 + 0.03 * len(k) + mdl_complexity(v, depth=depth + 1) for k, v in obj.items())
        )
    raise TypeError(f"Unsupported JSON value type: {type(obj).__name__}")


@dataclass
class NumericLeaf:
    """Reference to a mutable numeric leaf inside a JSON object."""

    path: tuple[str | int, ...]
    is_int: bool
    minimum: float
    maximum: float
    value: float


def extract_numeric_leaves(
    obj: JsonValue,
    schema: SchemaSpec | None = None,
    *,
    path: tuple[str | int, ...] = (),
) -> list[NumericLeaf]:
    """Collect all numeric (int/float, excluding bool) leaves and their schema bounds."""
    leaves: list[NumericLeaf] = []
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            child_schema = schema.properties.get(k) if schema else None
            leaves.extend(extract_numeric_leaves(obj[k], child_schema, path=(*path, k)))
    elif isinstance(obj, list):
        item_schema = schema.items if schema else None
        for idx, item in enumerate(obj):
            leaves.extend(extract_numeric_leaves(item, item_schema, path=(*path, idx)))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        is_int = isinstance(obj, int) and (schema is None or schema.type != "number")
        lo = schema.minimum if (schema and schema.minimum is not None) else (-10.0 if not is_int else -100)
        hi = schema.maximum if (schema and schema.maximum is not None) else (10.0 if not is_int else 100)
        leaves.append(
            NumericLeaf(
                path=path,
                is_int=is_int,
                minimum=float(lo),
                maximum=float(hi),
                value=float(obj),
            )
        )
    return leaves


def apply_numeric_leaves(
    obj: JsonValue,
    leaves: Sequence[NumericLeaf],
    values: Sequence[float] | np.ndarray,
) -> JsonValue:
    """Return a copy of `obj` with numeric leaves updated to `values`."""
    out = clone_json(obj)
    for leaf, raw_val in zip(leaves, values):
        val = float(np.clip(raw_val, leaf.minimum, leaf.maximum))
        new_val: int | float = int(round(val)) if leaf.is_int else float(round(val, 6))
        target = out
        for step in leaf.path[:-1]:
            target = target[step]
        target[leaf.path[-1]] = new_val
    return out


@dataclass
class SchemaSpec:
    """Lightweight JSON Schema specification guiding valid JSON search & enumeration."""

    type: str = "object"  # object, array, string, integer, number, boolean, null, any
    properties: dict[str, SchemaSpec] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    additional_properties: bool = True
    enum: tuple[JsonValue, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    items: SchemaSpec | None = None
    min_items: int = 0
    max_items: int = 4
    key_vocab: tuple[str, ...] = DEFAULT_KEY_VOCAB
    str_vocab: tuple[str, ...] = DEFAULT_STR_VOCAB
    max_depth: int = 3
    max_keys: int = 6

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SchemaSpec:
        """Construct a SchemaSpec from a standard JSON Schema dictionary."""
        raw_type = raw.get("type", "object" if "properties" in raw else "any")
        if isinstance(raw_type, list):
            raw_type = raw_type[0]
        props = {
            k: cls.from_dict(v)
            for k, v in raw.get("properties", {}).items()
        }
        items_raw = raw.get("items")
        items = cls.from_dict(items_raw) if isinstance(items_raw, dict) else None
        enum_raw = raw.get("enum")
        enum = tuple(enum_raw) if enum_raw is not None else None
        add_props = raw.get("additionalProperties", not bool(props))
        return cls(
            type=raw_type,
            properties=props,
            required=tuple(raw.get("required", ())),
            additional_properties=bool(add_props),
            enum=enum,
            minimum=raw.get("minimum"),
            maximum=raw.get("maximum"),
            items=items,
            min_items=int(raw.get("minItems", 0)),
            max_items=int(raw.get("maxItems", 4)),
            key_vocab=tuple(raw.get("x-key-vocab", DEFAULT_KEY_VOCAB)),
            str_vocab=tuple(raw.get("x-str-vocab", DEFAULT_STR_VOCAB)),
            max_depth=int(raw.get("x-max-depth", 3)),
            max_keys=int(raw.get("x-max-keys", max(6, len(props)))),
        )

    def sample(self, rng: np.random.Generator, *, depth: int = 0) -> JsonValue:
        """Sample a valid JSON value conforming to this schema."""
        if self.enum is not None:
            return clone_json(self.enum[int(rng.integers(0, len(self.enum)))])

        t = self.type
        if t == "any":
            choices = ["boolean", "integer", "number", "string"]
            if depth < self.max_depth:
                choices.extend(["object", "array"])
            t = str(rng.choice(choices))

        if t == "null":
            return None
        if t == "boolean":
            return bool(rng.integers(0, 2))
        if t == "integer":
            lo = int(self.minimum) if self.minimum is not None else -5
            hi = int(self.maximum) if self.maximum is not None else 10
            return int(rng.integers(lo, hi + 1))
        if t == "number":
            lo = float(self.minimum) if self.minimum is not None else -2.0
            hi = float(self.maximum) if self.maximum is not None else 2.0
            return float(round(rng.uniform(lo, hi), 4))
        if t == "string":
            return str(self.str_vocab[int(rng.integers(0, len(self.str_vocab)))])
        if t == "array":
            n = int(rng.integers(self.min_items, max(self.min_items + 1, min(self.max_items, 3) + 1)))
            item_spec = self.items or SchemaSpec(type="any", max_depth=max(0, self.max_depth - 1))
            return [item_spec.sample(rng, depth=depth + 1) for _ in range(n)]
        if t == "object":
            obj: dict[str, JsonValue] = {}
            for req_key in self.required:
                sub = self.properties.get(req_key, SchemaSpec(type="any", max_depth=max(0, self.max_depth - 1)))
                obj[req_key] = sub.sample(rng, depth=depth + 1)

            optional_known = [k for k in self.properties if k not in obj]
            for k in optional_known:
                if len(obj) < self.max_keys and rng.random() < 0.5:
                    obj[k] = self.properties[k].sample(rng, depth=depth + 1)

            if self.additional_properties and not self.properties:
                target_keys = int(rng.integers(1, min(4, self.max_keys) + 1))
                avail = [k for k in self.key_vocab if k not in obj]
                while len(obj) < target_keys and avail:
                    idx = int(rng.integers(0, len(avail)))
                    k = avail.pop(idx)
                    sub = SchemaSpec(type="any", max_depth=max(0, self.max_depth - 1))
                    obj[k] = sub.sample(rng, depth=depth + 1)
            return obj

        raise ValueError(f"Unsupported schema type: {t}")

    def mutate(self, obj: JsonValue, rng: np.random.Generator, *, depth: int = 0) -> JsonValue:
        """Apply a grammar-preserving random mutation to `obj`."""
        if self.enum is not None:
            if len(self.enum) <= 1:
                return clone_json(self.enum[0])
            candidates = [v for v in self.enum if v != obj]
            return clone_json(candidates[int(rng.integers(0, len(candidates)))] if candidates else self.enum[0])

        t = self.type
        if t == "any":
            if rng.random() < 0.15:
                return self.sample(rng, depth=depth)
            if isinstance(obj, bool):
                t = "boolean"
            elif isinstance(obj, int):
                t = "integer"
            elif isinstance(obj, float):
                t = "number"
            elif isinstance(obj, str):
                t = "string"
            elif isinstance(obj, list):
                t = "array"
            elif isinstance(obj, dict):
                t = "object"
            else:
                return self.sample(rng, depth=depth)

        if t == "null":
            return None
        if t == "boolean":
            return not bool(obj)
        if t == "integer":
            lo = int(self.minimum) if self.minimum is not None else -10
            hi = int(self.maximum) if self.maximum is not None else 20
            step = int(rng.choice([-3, -2, -1, 1, 2, 3]))
            return int(np.clip(int(obj) + step, lo, hi))
        if t == "number":
            lo = float(self.minimum) if self.minimum is not None else -5.0
            hi = float(self.maximum) if self.maximum is not None else 5.0
            scale = (hi - lo) * float(rng.choice([0.02, 0.1, 0.35]))
            val = float(obj) + float(rng.normal(0.0, scale))
            return float(round(np.clip(val, lo, hi), 5))
        if t == "string":
            others = [s for s in self.str_vocab if s != obj]
            return str(others[int(rng.integers(0, len(others)))]) if others else str(obj)
        if t == "array":
            arr = list(obj) if isinstance(obj, list) else []
            item_spec = self.items or SchemaSpec(type="any", max_depth=max(0, self.max_depth - 1))
            op = rng.random()
            if (op < 0.3 or not arr) and len(arr) < self.max_items:
                arr.append(item_spec.sample(rng, depth=depth + 1))
            elif op < 0.5 and len(arr) > self.min_items:
                arr.pop(int(rng.integers(0, len(arr))))
            elif arr:
                idx = int(rng.integers(0, len(arr)))
                arr[idx] = item_spec.mutate(arr[idx], rng, depth=depth + 1)
            return arr
        if t == "object":
            out = clone_json(obj) if isinstance(obj, dict) else {}
            if not isinstance(out, dict):
                return self.sample(rng, depth=depth)
            op = rng.random()
            known_optional = [k for k in self.properties if k not in out]
            removable = [k for k in out if k not in self.required]

            if op < 0.25 and len(out) < self.max_keys:
                if known_optional:
                    k = str(known_optional[int(rng.integers(0, len(known_optional)))])
                    out[k] = self.properties[k].sample(rng, depth=depth + 1)
                elif self.additional_properties:
                    avail = [k for k in self.key_vocab if k not in out]
                    if avail:
                        k = str(avail[int(rng.integers(0, len(avail)))])
                        sub = SchemaSpec(type="any", max_depth=max(0, self.max_depth - 1))
                        out[k] = sub.sample(rng, depth=depth + 1)
            elif op < 0.45 and removable and len(out) > max(1, len(self.required)):
                k = str(removable[int(rng.integers(0, len(removable)))])
                del out[k]
            elif out:
                k = str(list(out.keys())[int(rng.integers(0, len(out)))])
                sub = self.properties.get(k, SchemaSpec(type="any", max_depth=max(0, self.max_depth - 1)))
                out[k] = sub.mutate(out[k], rng, depth=depth + 1)
            else:
                return self.sample(rng, depth=depth)
            return out

        return self.sample(rng, depth=depth)

    def enumerate_finite(self, *, max_candidates: int = 5000) -> list[JsonValue]:
        """Enumerate valid JSONs for small finite discrete schemas.

        Raises ValueError if the schema contains unbounded continuous numbers or
        exceeds `max_candidates` during enumeration.
        """
        results = list(_iter_finite(self, max_candidates=max_candidates))
        return results


def _iter_finite(spec: SchemaSpec, *, max_candidates: int) -> Iterator[JsonValue]:
    if spec.enum is not None:
        for v in spec.enum[:max_candidates]:
            yield clone_json(v)
        return

    t = spec.type
    if t == "null":
        yield None
        return
    if t == "boolean":
        yield False
        yield True
        return
    if t == "integer":
        lo = int(spec.minimum) if spec.minimum is not None else -2
        hi = int(spec.maximum) if spec.maximum is not None else 5
        if hi - lo + 1 > max_candidates:
            raise ValueError("Integer range too large for exact finite enumeration.")
        for v in range(lo, hi + 1):
            yield v
        return
    if t == "string":
        for s in spec.str_vocab[:max_candidates]:
            yield s
        return
    if t == "number":
        raise ValueError("Exact enumeration does not support continuous 'number' fields; use 'search' or 'gradient'.")
    if t == "object":
        if not spec.properties:
            raise ValueError("Exact enumeration requires explicit `properties` on object schemas.")
        req_set = set(spec.required)
        keys = list(spec.properties.keys())
        per_key_choices: list[list[tuple[str, JsonValue] | None]] = []
        for k in keys:
            sub_vals = list(_iter_finite(spec.properties[k], max_candidates=max_candidates))
            if k in req_set:
                per_key_choices.append([(k, v) for v in sub_vals])
            else:
                per_key_choices.append([None, *[(k, v) for v in sub_vals]])

        count = 0
        for combo in itertools.product(*per_key_choices):
            obj = {item[0]: item[1] for item in combo if item is not None}
            yield obj
            count += 1
            if count >= max_candidates:
                raise ValueError(f"Schema exceeds max_candidates={max_candidates} for exact enumeration.")
        return

    raise ValueError(f"Exact enumeration not supported for schema type '{t}'.")
