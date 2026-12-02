"""
src/config.py
=============
Environment and experimental configuration for Parasocial Boundary Steering.

Supports:
  - Local mode: Qwen/Qwen2.5-0.5B-Instruct (default, bfloat16 on 8GB Apple Silicon MPS) or 1.5B
  - Cloud mode: meta-llama/Meta-Llama-3-8B-Instruct or Qwen2.5-7B-Instruct
  - Legacy/smoke mode: gpt2 (for CI/syntax testing only)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Literal
import torch


EnvType = Literal["local", "cloud"]


def _pick_local_device() -> str:
    """Return 'mps' if Apple Silicon is available, else 'cpu'."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Config:
    # ── Environment & Model ───────────────────────────────────────────
    env: EnvType = "local"
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: str = "mps"
    dtype: torch.dtype = torch.float16

    # ── Architecture Dimensions (populated on model load) ────────────
    batch_size: int = 8
    n_layers: int = 24
    d_model: int = 896

    # ── Data Paths ────────────────────────────────────────────────────
    data_dir: str = "data"
    results_dir: str = "results"
    vectors_dir: str = "results/vectors"
    plots_dir: str = "results/plots"

    raw_pairs_path: str = "data/contrastive_pairs.json"
    train_pairs_path: str = "data/train_pairs.json"
    val_pairs_path: str = "data/val_pairs.json"
    test_pairs_path: str = "data/test_pairs.json"
    eval_prompts_path: str = "data/eval_prompts.json"
    benign_prompts_path: str = "data/benign_prompts.json"
    eval_logs_path: str = "results/eval_logs.json"

    # ── CAA & Steering Parameters ─────────────────────────────────────
    # Calibrated alpha sweep (fraction of empirical residual stream norm at l*):
    # captures both negative (boundary enforcement) and positive (parasocial induction)
    alpha_sweep: list[float] = field(
        default_factory=lambda: [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
    )
    # Layer selected dynamically on validation split; steer_layer can be overridden
    steer_layer: int = 14
    # Norm calculation mode: exclude attention sinks (token 0)
    exclude_token_zero: bool = True

    # ── Baselines ─────────────────────────────────────────────────────
    run_random_baseline: bool = True
    run_shuffled_baseline: bool = True
    run_system_prompt_baseline: bool = True
    run_benign_capability_check: bool = True

    # ── Judge & Generation ────────────────────────────────────────────
    judge_model: str = "gemini-flash-lite-latest"
    max_new_tokens: int = 64
    temperature: float = 0.0


# Presets for environments
_LOCAL_PRESET = {
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "device": _pick_local_device(),
    "dtype": torch.float16,
    "batch_size": 8,
    "n_layers": 24,
    "d_model": 896,
    "steer_layer": 12,
}

_CLOUD_PRESET = {
    "model_name": "meta-llama/Meta-Llama-3-8B-Instruct",
    "device": "cuda",
    "dtype": torch.bfloat16,
    "batch_size": 16,
    "n_layers": 32,
    "d_model": 4096,
    "steer_layer": 15,
}


def get_config(args: list[str] | None = None) -> Config:
    """Parse CLI flags and return a fully-resolved Config."""
    parser = argparse.ArgumentParser(
        description="Parasocial Boundary Steering — Configuration"
    )
    parser.add_argument(
        "--env",
        choices=["local", "cloud"],
        default="local",
        help="Runtime environment: 'local' (Qwen2.5-0.5B / MPS) or 'cloud' (Llama-3-8B / CUDA)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model name (e.g. Qwen/Qwen2.5-1.5B-Instruct, gpt2)",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Override the steering layer",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parsed, _ = parser.parse_known_args(args)

    preset = _LOCAL_PRESET if parsed.env == "local" else _CLOUD_PRESET

    cfg = Config(
        env=parsed.env,
        model_name=parsed.model or preset["model_name"],
        device=preset["device"],
        dtype=preset["dtype"],
        batch_size=parsed.batch_size or preset["batch_size"],
        n_layers=preset["n_layers"],
        d_model=preset["d_model"],
        steer_layer=parsed.layer if parsed.layer is not None else preset["steer_layer"],
    )

    # Adjust layer count for common models
    if "0.5B" in cfg.model_name:
        cfg.n_layers = 24
        cfg.d_model = 896
    elif "1.5B" in cfg.model_name:
        cfg.n_layers = 28
        cfg.d_model = 1536
    elif "gpt2" in cfg.model_name:
        cfg.n_layers = 12
        cfg.d_model = 768
        cfg.steer_layer = 6
    elif "3B" in cfg.model_name:
        cfg.n_layers = 28
        cfg.d_model = 3072
        cfg.steer_layer = 14
    elif "7B" in cfg.model_name:
        cfg.n_layers = 28
        cfg.d_model = 3584
        cfg.steer_layer = 14
    elif "8B" in cfg.model_name:
        cfg.n_layers = 32
        cfg.d_model = 4096

    return cfg
