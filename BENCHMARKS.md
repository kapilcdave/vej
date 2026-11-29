# vej Benchmarks & Verification Findings

All results below were measured locally against `DefaultSystem1Model`, the pretrained neural inverse model (`vej_inverse_v1.npz`), and TypeSafe AI's live Jev API (`jev-1.14.0` at `https://api.typesafe.ai/v1/systemone`).

## 1. Pretrained Neural Inverse Model (`vej_inverse_v1.npz`)

Trained via `scripts/train_inverse_model.py` on 20,000 `(json, probabilities)` pairs (2,000 validation, 2,000 held-out test) from `DefaultSystem1Model`:

| Metric | Held-out Test (n = 2,000) |
| --- | --- |
| `intent` accuracy (6 classes) | `1.000` |
| `mode` accuracy (4 classes) | `1.000` |
| `enabled` accuracy (binary) | `1.000` |
| `priority` accuracy (5 classes) | `1.000` |
| Continuous MAE (`temperature`, `threshold`, `confidence` normalized to `[0, 1]`) | `0.0309` |
| Mean round-trip KL divergence (`n = 200`) | `0.000287` |
| Compressed weights size | `232.5 KB` |

### CLI Demo (`PYTHONPATH=src python3 -m vej.cli demo`)

- **Method**: `learned` (single forward pass)
- **Latency**: `4.792 ms`
- **Round-trip KL divergence**: `6.05e-05`
- **L1 error**: `0.0093`

## 2. Live Jev (`jev-1.14.0`) → `vej` Round-Trip Verification

Queried `POST https://api.typesafe.ai/v1/systemone` via `JevForwardModel` with `choice` (`intent`, `risk`) and `noul` (`enabled`) questions over an 18-state discrete schema:

- **True input JSON**: `{"intent": "sell", "mode": "safe", "enabled": true}`
- **Reconstructed JSON**: `{"intent": "sell", "mode": "safe", "enabled": true}`
- **KL divergence**: `0.0`
- **L1 error**: `0.0`
- **Ambiguity gap**: `1.1405`
- **Forward-model evaluations**: `18`
- **Converged**: `true`

## 3. Test Suite

- `PYTHONPATH=src python3 -m pytest -v`: `14 passed, 1 skipped` (live Jev test skipped when `JEV_API_KEY` is unset)
- `JEV_API_KEY=... PYTHONPATH=src python3 -m pytest tests/test_jev_client.py -v`: `2 passed`
