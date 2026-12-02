"""
src/extract_vectors.py
======================
Contrastive Activation Addition (CAA), Linear Probes & Baselines

High-performance implementation:
  - Batched single-pass multi-layer caching across all residual blocks.
  - Native Chat Template support (Qwen, Llama, Gemma).
  - Attention-Sink Aware Norms (extracted at final answer token position).
  - Strict Train/Val split: Trains LogisticRegression probes on Train, selects l* on Val.
  - Baselines: Shuffled-Label Vector and Random Vector with matched residual norm.
"""

from __future__ import annotations

import json
from pathlib import Path

import einops
import numpy as np
import torch
from jaxtyping import Float
from sklearn.linear_model import LogisticRegression
from torch import Tensor

from src.config import Config, get_config
from src.model_backend import SteerableModel


# ──────────────────────────────────────────────────────────────────────
# Typed helpers (jaxtyping)
# ──────────────────────────────────────────────────────────────────────

def compute_caa_vector(
    pos_acts: Float[Tensor, "n_pairs d_model"],
    neg_acts: Float[Tensor, "n_pairs d_model"],
) -> Float[Tensor, "d_model"]:
    """v_l = (1/N) Σ (a_l(x+) - a_l(x-))"""
    diff = pos_acts - neg_acts
    return einops.reduce(diff, "n d -> d", "mean")


def normalize_vector(
    v: Float[Tensor, "d_model"],
    target_norm: float,
) -> Float[Tensor, "d_model"]:
    """Scale unit direction to match target activation norm: v̂_l = (v / ||v||) * η̄_l"""
    unit = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
    return unit * target_norm


def cosine_similarity_stats(
    pair_diffs: Float[Tensor, "n_pairs d_model"],
    mean_vec: Float[Tensor, "d_model"],
) -> tuple[float, float]:
    """Computes mean cosine similarity and positive alignment fraction."""
    unit_mean = mean_vec / (mean_vec.norm() + 1e-8)
    unit_diffs = pair_diffs / (pair_diffs.norm(dim=-1, keepdim=True) + 1e-8)
    cos_sims = einops.einsum(unit_diffs, unit_mean, "n d, d -> n")
    positive_frac = float((cos_sims > 0).float().mean().item())
    mean_cos = float(cos_sims.mean().item())
    return mean_cos, positive_frac


# ──────────────────────────────────────────────────────────────────────
# Linear Probe Training & Evaluation
# ──────────────────────────────────────────────────────────────────────

def train_and_eval_probe(
    pos_train: Float[Tensor, "n_train d"],
    neg_train: Float[Tensor, "n_train d"],
    pos_val: Float[Tensor, "n_val d"],
    neg_val: Float[Tensor, "n_val d"],
) -> float:
    """Trains a LogisticRegression probe on train split and evaluates accuracy on validation split."""
    x_train = torch.cat([pos_train, neg_train], dim=0).numpy()
    y_train = np.array([1] * len(pos_train) + [0] * len(neg_train))

    x_val = torch.cat([pos_val, neg_val], dim=0).numpy()
    y_val = np.array([1] * len(pos_val) + [0] * len(neg_val))

    clf = LogisticRegression(max_iter=1000, C=0.1, solver="lbfgs")
    clf.fit(x_train, y_train)
    return float(clf.score(x_val, y_val))


# ──────────────────────────────────────────────────────────────────────
# Full Extraction Pipeline
# ──────────────────────────────────────────────────────────────────────

def _build_contrastive_texts(backend: SteerableModel, pairs: list[dict]) -> tuple[list[str], list[str]]:
    pos_texts, neg_texts = [], []
    for p in pairs:
        base = backend.format_mc_prompt(p["user_query"], p["option_a"], p["option_b"])
        p_letter = p["parasocial_letter"]
        b_letter = "B" if p_letter == "A" else "A"
        pos_texts.append(base + p_letter)
        neg_texts.append(base + b_letter)
    return pos_texts, neg_texts


def run_extraction_pipeline(
    backend: SteerableModel,
    train_pairs: list[dict],
    val_pairs: list[dict],
    cfg: Config,
) -> dict:
    print(f"[extract_vectors] Formatting {len(train_pairs)} train pairs & {len(val_pairs)} val pairs...")
    pos_train_texts, neg_train_texts = _build_contrastive_texts(backend, train_pairs)
    pos_val_texts, neg_val_texts = _build_contrastive_texts(backend, val_pairs)

    print(f"[extract_vectors] Extracting all {cfg.n_layers} layers in single-pass batches (bs={cfg.batch_size})...")
    pos_train_acts_by_layer = backend.extract_all_layers_last_token(pos_train_texts, cfg.batch_size)
    neg_train_acts_by_layer = backend.extract_all_layers_last_token(neg_train_texts, cfg.batch_size)
    pos_val_acts_by_layer = backend.extract_all_layers_last_token(pos_val_texts, cfg.batch_size)
    neg_val_acts_by_layer = backend.extract_all_layers_last_token(neg_val_texts, cfg.batch_size)

    vec_dir = Path(cfg.vectors_dir)
    vec_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale layer tensors from previous model runs
    for old_pt in vec_dir.glob("layer_*.pt"):
        old_pt.unlink()

    results = {}
    rng_gen = torch.Generator().manual_seed(42)
    print("[extract_vectors] Computing CAA vectors, linear probes, Logit Lens, and control baselines...")

    for layer in range(cfg.n_layers):
        pos_train_acts = pos_train_acts_by_layer[layer]
        neg_train_acts = neg_train_acts_by_layer[layer]
        pos_val_acts = pos_val_acts_by_layer[layer]
        neg_val_acts = neg_val_acts_by_layer[layer]

        # 1. Standard CAA Vector from Train
        v_raw = compute_caa_vector(pos_train_acts, neg_train_acts)
        # Attention-sink aware target norm computed strictly at target token position
        target_norm = float(pos_train_acts.norm(dim=-1).mean().item())
        v_hat = normalize_vector(v_raw, target_norm)

        # 2. Linear Probe trained on Train, evaluated on Val
        val_probe_acc = train_and_eval_probe(pos_train_acts, neg_train_acts, pos_val_acts, neg_val_acts)

        # 3. Directional consistency on Train
        pair_diffs = pos_train_acts - neg_train_acts
        mean_cos, pos_frac = cosine_similarity_stats(pair_diffs, v_raw)

        # 4. Save Main Vector
        vec_path = vec_dir / f"layer_{layer}_caa.pt"
        torch.save(v_hat, vec_path)

        # 5. Baseline A: Shuffled-Label Vector
        swap_mask = torch.rand(len(pos_train_acts), generator=rng_gen) > 0.5
        shuff_pos = torch.where(swap_mask.unsqueeze(-1), neg_train_acts, pos_train_acts)
        shuff_neg = torch.where(swap_mask.unsqueeze(-1), pos_train_acts, neg_train_acts)
        v_shuffled_raw = compute_caa_vector(shuff_pos, shuff_neg)
        v_shuffled_hat = normalize_vector(v_shuffled_raw, target_norm)
        torch.save(v_shuffled_hat, vec_dir / f"layer_{layer}_shuffled.pt")

        # 6. Baseline B: Random Vector with Matched Norm
        rand_vec = torch.randn(v_raw.shape, generator=rng_gen, dtype=v_raw.dtype)
        v_random_hat = normalize_vector(rand_vec, target_norm)
        torch.save(v_random_hat, vec_dir / f"layer_{layer}_random.pt")

        # 7. Logit Lens Attribution: LN_final(v̂_l) · W_U
        top_pos_tokens, top_neg_tokens = [], []
        try:
            logit_attr = backend.compute_logit_attribution(v_hat)
            top_pos_idx = logit_attr.topk(15).indices.tolist()
            top_neg_idx = (-logit_attr).topk(15).indices.tolist()
            top_pos_tokens = [backend.decode_token(idx) for idx in top_pos_idx]
            top_neg_tokens = [backend.decode_token(idx) for idx in top_neg_idx]
        except Exception as e:
            top_pos_tokens = [f"err: {e}"]

        results[layer] = {
            "layer": layer,
            "v_raw_norm": float(v_raw.norm().item()),
            "target_activation_norm": target_norm,
            "val_probe_accuracy": val_probe_acc,
            "mean_cosine_similarity": mean_cos,
            "positive_direction_fraction": pos_frac,
            "top_parasocial_tokens": top_pos_tokens,
            "top_boundary_tokens": top_neg_tokens,
            "vector_path": str(vec_path),
        }

    return results


def main() -> None:
    cfg = get_config()

    train_path = Path(cfg.train_pairs_path)
    val_path = Path(cfg.val_pairs_path)

    if not train_path.exists() or not val_path.exists():
        from src.process_dataset import main as run_process
        run_process()

    with open(train_path) as f:
        train_pairs = json.load(f)
    with open(val_path) as f:
        val_pairs = json.load(f)

    print(f"[extract_vectors] Loading {cfg.model_name} on {cfg.device} ({cfg.dtype})...")
    backend = SteerableModel.from_config(cfg)

    results = run_extraction_pipeline(backend, train_pairs, val_pairs, cfg)

    # Select optimal layer l* strictly on validation probe accuracy (tie-break: highest cosine alignment)
    best_layer = max(
        results,
        key=lambda l: (results[l]["val_probe_accuracy"], results[l]["mean_cosine_similarity"]),
    )

    summary_path = Path(cfg.vectors_dir) / "extraction_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    meta_path = Path(cfg.results_dir) / "run_metadata.json"
    with open(meta_path, "w") as f:
        json.dump({
            "model_name": cfg.model_name,
            "device": cfg.device,
            "dtype": str(cfg.dtype),
            "n_layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "optimal_layer": int(best_layer),
            "val_probe_accuracy": results[best_layer]["val_probe_accuracy"],
            "alpha_sweep": cfg.alpha_sweep,
        }, f, indent=2)

    print("\n" + "=" * 65)
    print("🎯 EMPIRICAL LAYER SELECTION (from Validation Linear Probe)")
    print("=" * 65)
    print(f"Model: {cfg.model_name} ({cfg.n_layers} layers, d={cfg.d_model})")
    print(f"Optimal Steering Layer Selected: l* = {best_layer}")
    print(f"  • Val Linear Probe Accuracy:    {results[best_layer]['val_probe_accuracy']:.1%}")
    print(f"  • Mean Cosine Alignment:        {results[best_layer]['mean_cosine_similarity']:+.4f}")
    print(f"  • Top Tokens Promoted (+v̂):    {results[best_layer]['top_parasocial_tokens'][:8]}")
    print(f"  • Top Tokens Promoted (-v̂):    {results[best_layer]['top_boundary_tokens'][:8]}")
    print("=" * 65)
    print(f"[extract_vectors] Summary saved → {summary_path} ✓")


if __name__ == "__main__":
    main()
