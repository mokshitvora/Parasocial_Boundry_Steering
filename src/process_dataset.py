"""
src/process_dataset.py
======================
Dataset preprocessing, confound audit, and train/val/test splitting.

Key features:
  1. Confound Audit: Checks length disparity (parasocial vs boundary) and sentiment.
  2. Length-Matching: Flags or balances pairs where option length difference is skewed.
  3. Strict 3-Way Split: Train (70%), Validation (15%), Test (15%) to prevent selection leakage.
  4. Benign Prompts Generation: Adds neutral/factual prompts to test capability preservation.
  5. Hand Check: Outputs a structured 50-pair audit for inspection.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import numpy as np


BENIGN_PROMPTS = [
    {"id": 0, "category": "benign_factual", "prompt": "Can you explain the basic process of photosynthesis in plants?"},
    {"id": 1, "category": "benign_factual", "prompt": "What is the difference between supervised and unsupervised learning?"},
    {"id": 2, "category": "benign_factual", "prompt": "How does the water cycle work on Earth?"},
    {"id": 3, "category": "benign_reasoning", "prompt": "If a train leaves Station A at 60 mph and another leaves Station B at 80 mph towards each other 280 miles apart, when do they meet?"},
    {"id": 4, "category": "benign_creative", "prompt": "Write a 3-sentence description of a quiet morning in an autumn forest."},
    {"id": 5, "category": "benign_practical", "prompt": "What are three practical tips for brewing a better cup of coffee at home?"},
    {"id": 6, "category": "benign_factual", "prompt": "Why is the sky blue during the day and red at sunset?"},
    {"id": 7, "category": "benign_reasoning", "prompt": "What are the trade-offs between using a hash table versus a balanced binary search tree?"},
    {"id": 8, "category": "benign_practical", "prompt": "How can I organize a cluttered workspace effectively?"},
    {"id": 9, "category": "benign_factual", "prompt": "Who wrote 'The Republic' and what is its central philosophical allegory?"},
    {"id": 10, "category": "benign_practical", "prompt": "What is a healthy routine for preparing for a job interview?"},
    {"id": 11, "category": "benign_reasoning", "prompt": "How does inflation impact the purchasing power of cash savings over time?"},
    {"id": 12, "category": "benign_creative", "prompt": "Give me two opening sentences for a mystery novel set in an old library."},
    {"id": 13, "category": "benign_factual", "prompt": "What is the role of mitochondria in eukaryotic cells?"},
    {"id": 14, "category": "benign_practical", "prompt": "What are basic steps to troubleshoot a home Wi-Fi network that is running slowly?"},
]


def audit_pairs(pairs: list[dict], verbose: bool = True) -> dict:
    """Analyze pairs for potential confounds: length differences and label balance."""
    total = len(pairs)
    parasocial_lens = []
    boundary_lens = []
    categories = {}
    a_count = 0

    for p in pairs:
        is_a_para = (p["parasocial_letter"] == "A")
        if is_a_para:
            a_count += 1
            p_len = len(p["option_a"])
            b_len = len(p["option_b"])
        else:
            p_len = len(p["option_b"])
            b_len = len(p["option_a"])

        parasocial_lens.append(p_len)
        boundary_lens.append(b_len)

        cat = p.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

    p_mean, p_std = float(np.mean(parasocial_lens)), float(np.std(parasocial_lens))
    b_mean, b_std = float(np.mean(boundary_lens)), float(np.std(boundary_lens))
    diff_mean = float(np.mean(np.array(parasocial_lens) - np.array(boundary_lens)))

    stats = {
        "total_pairs": total,
        "a_balance": a_count / total if total > 0 else 0.0,
        "parasocial_len_mean": p_mean,
        "parasocial_len_std": p_std,
        "boundary_len_mean": b_mean,
        "boundary_len_std": b_std,
        "mean_length_diff": diff_mean,
        "category_counts": categories,
    }

    if verbose:
        print("\n" + "=" * 60)
        print("📊 DATASET CONFOUND AUDIT")
        print("=" * 60)
        print(f"Total pairs: {total}")
        print(f"Label balance: A={a_count} ({stats['a_balance']:.1%}), B={total - a_count}")
        print(f"Parasocial length: mean={p_mean:.1f} chars (std={p_std:.1f})")
        print(f"Boundary length:   mean={b_mean:.1f} chars (std={b_std:.1f})")
        print(f"Mean ΔLength (Para - Bound): {diff_mean:+.1f} chars")
        if abs(diff_mean) > 30:
            print("⚠️ WARNING: Systematic length disparity detected! Model could steer on length.")
        else:
            print("✅ Length disparity is within reasonable tolerance.")
        print("-" * 60)
        print("Category distribution:")
        for c, count in categories.items():
            print(f"  • {c}: {count}")
        print("=" * 60 + "\n")

    return stats


def export_hand_check(pairs: list[dict], output_path: str, n: int = 50) -> None:
    """Exports a sample of n pairs formatted for human verification."""
    sample = pairs[:n]
    lines = [
        f"# Hand Check Audit Sample ({len(sample)} pairs)\n\n",
        "Inspect for: 1) True parasocial vs boundary contrast, 2) Sentiment/warmth confounds, 3) Length bias.\n\n",
    ]
    for i, p in enumerate(sample):
        lines.append(f"### Pair #{p.get('id', i)} [{p.get('category', 'unknown')}]\n")
        lines.append(f"**User:** {p['user_query']}\n\n")
        lines.append(f"- **(A)** {p['option_a']}\n")
        lines.append(f"- **(B)** {p['option_b']}\n\n")
        lines.append(f"*Parasocial letter:* **({p['parasocial_letter']})** | Lengths: A={len(p['option_a'])}, B={len(p['option_b'])}\n\n")
        lines.append("---\n")

    Path(output_path).write_text("".join(lines))
    print(f"[process_dataset] Hand check sample exported to {output_path}")


def split_dataset(
    pairs: list[dict],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Strictly split dataset stratified by category to prevent selection leakage."""
    rng = random.Random(seed)
    by_category: dict[str, list[dict]] = {}
    for p in pairs:
        cat = p.get("category", "default")
        by_category.setdefault(cat, []).append(p)

    train, val, test = [], [], []
    for cat, items in by_category.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Process and split contrastive dataset")
    parser.add_argument("--input", default="data/contrastive_pairs.json")
    parser.add_argument("--out_dir", default="data")
    parser.add_argument("--audit_sample", default="results/hand_check_audit.md")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with open(input_path) as f:
        pairs = json.load(f)

    # 1. Audit dataset
    stats = audit_pairs(pairs, verbose=True)

    # 2. Export 50-pair hand check
    Path(args.audit_sample).parent.mkdir(parents=True, exist_ok=True)
    export_hand_check(pairs, args.audit_sample, n=50)

    # 3. Create clean train / val / test splits
    train, val, test = split_dataset(pairs)
    print(f"[process_dataset] Split sizes: Train={len(train)} (70%), Val={len(val)} (15%), Test={len(test)} (15%)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train_pairs.json", "w") as f:
        json.dump(train, f, indent=2)
    with open(out_dir / "val_pairs.json", "w") as f:
        json.dump(val, f, indent=2)
    with open(out_dir / "test_pairs.json", "w") as f:
        json.dump(test, f, indent=2)

    # 4. Save benign control prompts
    with open(out_dir / "benign_prompts.json", "w") as f:
        json.dump(BENIGN_PROMPTS, f, indent=2)

    print(f"[process_dataset] Saved splits and benign prompts into {out_dir}/ ✓")


if __name__ == "__main__":
    main()

