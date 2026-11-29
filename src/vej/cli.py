"""Command-line interface for vej."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from vej import get_default_model, invert_detailed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vej",
        description="jev backwards: invert output probabilities into input JSON.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inv = sub.add_parser("invert", help="Invert a JSON array or object of probabilities.")
    inv.add_argument(
        "probs",
        help="Probability vector/mapping as a JSON string, or '-' to read from stdin.",
    )
    inv.add_argument("--schema", help="Optional path to a JSON Schema file.", default=None)
    inv.add_argument("--budget", type=int, default=1200, help="Forward-model evaluation budget.")
    inv.add_argument("--seed", type=int, default=0, help="Random seed.")
    inv.add_argument("--detailed", action="store_true", help="Output full diagnostics JSON.")

    demo = sub.add_parser("demo", help="Run a round-trip jev -> vej demonstration.")
    demo.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)

    if args.command == "invert":
        raw_str = sys.stdin.read() if args.probs == "-" else args.probs
        probs = json.loads(raw_str)
        schema = None
        if args.schema:
            with open(args.schema, "r", encoding="utf-8") as f:
                schema = json.load(f)
        res = invert_detailed(probs, schema=schema, budget=args.budget, seed=args.seed)
        if args.detailed:
            payload = {
                "reconstructed": res.reconstructed,
                "kl_divergence": res.kl_divergence,
                "js_divergence": res.js_divergence,
                "l1_error": res.l1_error,
                "ambiguity_gap": res.ambiguity_gap,
                "evaluations": res.evaluations,
                "converged": res.converged,
                "method": res.method,
            }
            print(json.dumps(payload, indent=2))
        else:
            print(json.dumps(res.reconstructed, indent=2))
        return 0

    if args.command == "demo":
        import time

        model = get_default_model()
        true_json = {
            "intent": "buy",
            "mode": "fast",
            "enabled": True,
            "priority": 4,
            "temperature": 0.73,
            "threshold": -1.15,
            "confidence": 0.88,
        }
        probs = model.predict_probs(true_json)
        t0 = time.perf_counter()
        res = invert_detailed(probs)
        ms = (time.perf_counter() - t0) * 1000.0
        print(json.dumps({
            "method": res.method,
            "true_json": true_json,
            "reconstructed": res.reconstructed,
            "kl_divergence": res.kl_divergence,
            "l1_error": res.l1_error,
            "latency_ms": round(ms, 3),
        }, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
