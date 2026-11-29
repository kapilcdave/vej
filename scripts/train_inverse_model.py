"""Train the multi-head neural inverse model (probabilities -> JSON) on DefaultSystem1Model."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from vej.distributions import kl_divergence
from vej.learned import (
    DEFAULT_INVERSE_SCHEMA,
    LearnedInverseModel,
    encode_targets,
    featurize_probs,
)
from vej.models import DefaultSystem1Model


def generate_dataset(n: int, *, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray], list[dict]]:
    rng = np.random.default_rng(seed)
    fwd = DefaultSystem1Model()
    jsons: list[dict] = []
    probs: list[np.ndarray] = []
    for _ in range(n):
        obj = DEFAULT_INVERSE_SCHEMA.sample(rng)
        jsons.append(obj)
        probs.append(fwd.predict_probs(obj))
    x = featurize_probs(np.vstack(probs), prob_dim=16)
    targets = encode_targets(jsons)
    return x, targets, jsons


def train(
    *,
    n_train: int = 20000,
    n_val: int = 2000,
    n_test: int = 2000,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-5,
    seed: int = 42,
) -> dict[str, float]:
    t0 = time.perf_counter()
    print(f"Generating datasets: train={n_train}, val={n_val}, test={n_test}...")
    x_train, y_train, _ = generate_dataset(n_train, seed=seed)
    x_val, y_val, _ = generate_dataset(n_val, seed=seed + 1)
    x_test, y_test, jsons_test = generate_dataset(n_test, seed=seed + 2)

    model = LearnedInverseModel.init_random(prob_dim=16, h1=128, h2=64, seed=seed)
    model.mean = x_train.mean(axis=0)
    model.std = np.maximum(x_train.std(axis=0), 1e-6)

    param_names = model._param_names()
    m = {name: np.zeros_like(getattr(model, name)) for name in param_names}
    v = {name: np.zeros_like(getattr(model, name)) for name in param_names}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    rng = np.random.default_rng(seed)

    best_val_loss = float("inf")
    best_state = {name: getattr(model, name).copy() for name in param_names}

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        lr_t = lr * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / epochs))

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            bsz = xb.shape[0]
            out = model.forward_batch(xb)

            # Softmax CE gradients
            d_intent = out["p_intent"].copy()
            d_intent[np.arange(bsz), y_train["intent"][idx]] -= 1.0
            d_intent /= bsz

            d_mode = out["p_mode"].copy()
            d_mode[np.arange(bsz), y_train["mode"][idx]] -= 1.0
            d_mode /= bsz

            d_priority = out["p_priority"].copy()
            d_priority[np.arange(bsz), y_train["priority"][idx]] -= 1.0
            d_priority /= bsz

            # BCE gradient for enabled
            d_enabled = (out["p_enabled"] - y_train["enabled"][idx]) / bsz

            # MSE gradient for continuous unit targets (weighted 4.0)
            cont_u = out["cont_unit"]
            d_cont_raw = 4.0 * 2.0 * (cont_u - y_train["cont"][idx]) / (bsz * 3.0)
            d_cont = d_cont_raw * cont_u * (1.0 - cont_u)

            a3 = out["a3"]
            a2 = out["a2"]
            a1 = out["a1"]
            x_norm = out["x"]

            grads: dict[str, np.ndarray] = {}
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                grads["w_intent"] = a3.T @ d_intent + weight_decay * model.w_intent
                grads["b_intent"] = d_intent.sum(axis=0)
                grads["w_mode"] = a3.T @ d_mode + weight_decay * model.w_mode
                grads["b_mode"] = d_mode.sum(axis=0)
                grads["w_enabled"] = a3.T @ d_enabled + weight_decay * model.w_enabled
                grads["b_enabled"] = d_enabled.sum(axis=0)
                grads["w_priority"] = a3.T @ d_priority + weight_decay * model.w_priority
                grads["b_priority"] = d_priority.sum(axis=0)
                grads["w_cont"] = a3.T @ d_cont + weight_decay * model.w_cont
                grads["b_cont"] = d_cont.sum(axis=0)

                da3 = (
                    d_intent @ model.w_intent.T
                    + d_mode @ model.w_mode.T
                    + d_enabled @ model.w_enabled.T
                    + d_priority @ model.w_priority.T
                    + d_cont @ model.w_cont.T
                )
                dz3 = da3 * (1.0 - a3 * a3)
                grads["w3"] = a2.T @ dz3 + weight_decay * model.w3
                grads["b3"] = dz3.sum(axis=0)

                da2 = dz3 @ model.w3.T
                dz2 = da2 * (1.0 - out["z2_tanh"] ** 2)
                grads["w2"] = a1.T @ dz2 + weight_decay * model.w2
                grads["b2"] = dz2.sum(axis=0)

                da1 = dz2 @ model.w2.T + da2  # residual path
                dz1 = da1 * (1.0 - a1 * a1)
                grads["w1"] = x_norm.T @ dz1 + weight_decay * model.w1
                grads["b1"] = dz1.sum(axis=0)

            step += 1
            for name in param_names:
                g = grads[name]
                m[name] = beta1 * m[name] + (1.0 - beta1) * g
                v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
                m_hat = m[name] / (1.0 - beta1**step)
                v_hat = v[name] / (1.0 - beta2**step)
                param = getattr(model, name)
                setattr(model, name, param - lr_t * m_hat / (np.sqrt(v_hat) + eps))

        val_metrics = evaluate_loss(model, x_val, y_val)
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = {name: getattr(model, name).copy() for name in param_names}

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:02d}/{epochs} | val_loss={val_metrics['loss']:.4f} "
                f"| intent_acc={val_metrics['intent_acc']:.3f} "
                f"| mode_acc={val_metrics['mode_acc']:.3f} "
                f"| enabled_acc={val_metrics['enabled_acc']:.3f} "
                f"| prio_acc={val_metrics['priority_acc']:.3f} "
                f"| cont_mae={val_metrics['cont_mae']:.4f}"
            )

    for name, arr in best_state.items():
        setattr(model, name, arr)

    test_metrics = evaluate_loss(model, x_test, y_test)
    # Round-trip KL evaluation on test set
    fwd = DefaultSystem1Model()
    kls = []
    for obj in jsons_test[:200]:
        p_obs = fwd.predict_probs(obj)
        pred_json = model.predict(p_obs)
        p_hat = fwd.predict_probs(pred_json)
        kls.append(kl_divergence(p_obs, p_hat))
    test_metrics["mean_roundtrip_kl"] = float(np.mean(kls))
    test_metrics["train_seconds"] = round(time.perf_counter() - t0, 2)

    out_path = model.save()
    print(f"\nSaved trained weights to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print("Held-out test metrics:", json.dumps(test_metrics, indent=2))
    return test_metrics


def evaluate_loss(
    model: LearnedInverseModel, x: np.ndarray, y: dict[str, np.ndarray]
) -> dict[str, float]:
    out = model.forward_batch(x)
    n = x.shape[0]
    ce_intent = -np.mean(np.log(np.maximum(out["p_intent"][np.arange(n), y["intent"]], 1e-12)))
    ce_mode = -np.mean(np.log(np.maximum(out["p_mode"][np.arange(n), y["mode"]], 1e-12)))
    ce_prio = -np.mean(np.log(np.maximum(out["p_priority"][np.arange(n), y["priority"]], 1e-12)))
    p_en = np.clip(out["p_enabled"], 1e-12, 1.0 - 1e-12)
    bce_en = -np.mean(y["enabled"] * np.log(p_en) + (1.0 - y["enabled"]) * np.log(1.0 - p_en))
    mse_cont = float(np.mean((out["cont_unit"] - y["cont"]) ** 2))
    loss = float(ce_intent + ce_mode + ce_prio + bce_en + 4.0 * mse_cont)

    return {
        "loss": loss,
        "intent_acc": float(np.mean(np.argmax(out["p_intent"], axis=1) == y["intent"])),
        "mode_acc": float(np.mean(np.argmax(out["p_mode"], axis=1) == y["mode"])),
        "enabled_acc": float(np.mean((out["p_enabled"] >= 0.5) == (y["enabled"] >= 0.5))),
        "priority_acc": float(np.mean(np.argmax(out["p_priority"], axis=1) == y["priority"])),
        "cont_mae": float(np.mean(np.abs(out["cont_unit"] - y["cont"]))),
    }


if __name__ == "__main__":
    train()
