# vej

**jev backwards.**

`vej` is an inverse system-1 model. Give it the output probabilities from [`jev`](https://github.com/kapilcdave/jev) (or any `ForwardModel` / callable mapping JSON to a token probability distribution) and it reconstructs the most likely input JSON that produced them.

## How it works

```
jev:  input JSON  ──▶  probabilities
vej:  probabilities ──▶  input JSON
```

Given an observed probability distribution $p_{\text{obs}} \in \Delta^{V-1}$ (dense vector or sparse top-$k$ token mapping), `vej` solves the regularized inverse problem:

$$\hat{x} = \arg\min_{x \in \mathcal{J}} D_{\text{KL}}\!\left(p_{\text{obs}} \,\|\, f(x)\right) + \lambda \, R(x)$$

where $f$ is the forward System-1 model and $R(x)$ is a Minimum Description Length (MDL) structural complexity prior that breaks ties in favor of the simplest valid JSON.

### Solvers & Learned Inverse Model
- **Pretrained multi-head neural inverse model** (`method="learned"`, default when `model=None` and `schema=None`): a 3-layer residual tanh-MLP (`vej_inverse_v1.npz`) trained on 20,000 `(json, probabilities)` pairs from `DefaultSystem1Model` that directly predicts structured JSON (`intent`, `mode`, `enabled`, `priority`, `temperature`, `threshold`, `confidence`) in a single ~5ms forward pass (100% held-out discrete accuracy, `0.00029` mean round-trip KL).
- **Exact finite enumeration** (`method="exact"`): provably global optimum over bounded discrete schemas, with exact **ambiguity gap** ($\mathcal{L}(x_{(2)}) - \mathcal{L}(x_{(1)})$) for identifiability checking.
- **Hybrid grammar-guided search + continuous polish** (`method="search"` / `"auto"` with custom `model` or `schema`):
  1. Optional **amortized warm-start** (`AmortizedInverter`) trained on `(json, probs)` pairs.
  2. Multi-chain **beam + simulated annealing** over grammar-preserving JSON AST mutations with canonical memoization.
  3. Bounded **Powell continuous refinement** on numeric leaf values (`float` paths) plus finite-difference **numeric sensitivity** diagnostics.

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```python
from vej import invert

prompt_json = invert(probabilities)
```

With an explicit forward model, JSON Schema, and full diagnostics:

```python
from vej import MLPSystem1Model, invert_detailed

model = MLPSystem1Model.random(vocab_size=24, hidden_dim=48, seed=123)
schema = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "x-str-vocab": ["buy", "sell", "hold"]},
        "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
        "enabled": {"type": "boolean"},
    },
    "required": ["intent", "temperature", "enabled"],
}

probs = model.predict_probs({"intent": "buy", "temperature": 0.73, "enabled": True})
result = invert_detailed(probs, model=model, schema=schema, budget=1500)

print(result.reconstructed)
print(result.kl_divergence, result.ambiguity_gap, result.converged)
```

## Live Jev API (`JevForwardModel`)

`vej` includes a direct adapter for TypeSafe AI's live Jev `/v1/systemone` endpoint:

```python
import os
from vej import JevForwardModel, SchemaSpec, invert_detailed

os.environ["JEV_API_KEY"] = "apikey_..."

jev = JevForwardModel(
    questions={
        "intent": {
            "type": "choice",
            "instructions": "What trading action is requested?",
            "criteria": {"buy": "Buying", "sell": "Selling", "hold": "Holding"},
        },
        "enabled": {
            "type": "noul",
            "instructions": "Is the strategy active?",
            "criteria": {"true": "Enabled is true", "false": "Enabled is false"},
        },
    }
)

obs_probs = jev.predict_probs({"intent": "sell", "enabled": True})
res = invert_detailed(obs_probs, model=jev, schema=schema, method="exact")
print(res.reconstructed)  # {"intent": "sell", "enabled": True}
```

## CLI

```bash
PYTHONPATH=src python3 -m vej.cli demo
```

## License

MIT
