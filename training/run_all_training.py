#!/usr/bin/env python3
"""
run_all_training.py
───────────────────
Master training script — trains ALL 3 models sequentially on your GPU.
Outputs: emotion_model.pt, mindcast_model.pt, drug_gnn.pt

Usage:
  python run_all_training.py --demo          # all synthetic, 20-30 min total
  python run_all_training.py --real          # uses downloaded datasets

After training, copy weights to backend/:
  cp *.pt ../backend/
"""

import subprocess
import sys
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

DEMO_CONFIGS = [
    {
        "name":   "EmotionNet (EfficientNetV2-S)",
        "script": "train_efficientnet_emotion.py",
        "args":   ["--demo", "--epochs", "25", "--batch_size", "64", "--output", "emotion_model.pt"],
        "expected_accuracy": "68-75% (synthetic)",
        "output": "emotion_model.pt",
    },
    {
        "name":   "MindCast TFT",
        "script": "train_mindcast.py",
        "args":   ["--demo", "--epochs", "40", "--batch_size", "128", "--output", "mindcast_model.pt"],
        "expected_accuracy": "val_loss < 0.08",
        "output": "mindcast_model.pt",
    },
    {
        "name":   "Drug Interaction GNN",
        "script": "train_drug_gnn.py",
        "args":   ["--demo", "--epochs", "60", "--batch_size", "32", "--output", "drug_gnn.pt"],
        "expected_accuracy": "85-92%, danger-recall > 90%",
        "output": "drug_gnn.pt",
    },
]

REAL_CONFIGS = [
    {
        "name":   "EmotionNet (EfficientNetV2-S on FER2013)",
        "script": "train_efficientnet_emotion.py",
        "args":   ["--dataset", "fer2013", "--data_dir", "./fer2013",
                   "--epochs", "30", "--batch_size", "64", "--output", "emotion_model.pt"],
        "expected_accuracy": "82-88%",
        "output": "emotion_model.pt",
    },
    {
        "name":   "MindCast TFT (synthetic — DAIC-WOZ optional)",
        "script": "train_mindcast.py",
        "args":   ["--demo", "--epochs", "50", "--batch_size", "128", "--output", "mindcast_model.pt"],
        "expected_accuracy": "val_loss < 0.06",
        "output": "mindcast_model.pt",
    },
    {
        "name":   "Drug GNN",
        "script": "train_drug_gnn.py",
        "args":   ["--epochs", "80", "--batch_size", "32", "--output", "drug_gnn.pt"],
        "expected_accuracy": "88-94%",
        "output": "drug_gnn.pt",
    },
]


def run_training(configs):
    results = []
    total_start = time.time()

    for i, cfg in enumerate(configs, 1):
        print(f"\n{'█'*60}")
        print(f"  [{i}/{len(configs)}] Training: {cfg['name']}")
        print(f"  Expected: {cfg['expected_accuracy']}")
        print(f"{'█'*60}")

        t0  = time.time()
        cmd = [sys.executable, cfg["script"]] + cfg["args"]
        result = subprocess.run(cmd, cwd=Path(__file__).parent)
        elapsed = time.time() - t0

        success = result.returncode == 0 and Path(cfg["output"]).exists()
        results.append({
            "name":    cfg["name"],
            "output":  cfg["output"],
            "elapsed": elapsed,
            "success": success,
        })

        status = "✅" if success else "❌"
        print(f"\n{status} {cfg['name']} — {elapsed/60:.1f} min")

    # Summary
    total = time.time() - total_start
    print(f"\n{'═'*60}")
    print(f"  TRAINING COMPLETE — {total/60:.1f} min total")
    print(f"{'═'*60}")
    for r in results:
        status = "✅" if r["success"] else "❌"
        print(f"  {status} {r['name']:<40} {r['elapsed']/60:.1f} min")

    print(f"\nNext steps:")
    print(f"  cp emotion_model.pt mindcast_model.pt drug_gnn.pt ../backend/")
    print(f"  # Restart backend — models auto-load on startup")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true", help="All synthetic, fastest")
    p.add_argument("--real", action="store_true", help="Real datasets")
    p.add_argument("--only", choices=["emotion", "mindcast", "drugs"], help="Train one model only")
    args = p.parse_args()

    configs = REAL_CONFIGS if args.real else DEMO_CONFIGS

    if args.only:
        idx_map = {"emotion": 0, "mindcast": 1, "drugs": 2}
        configs = [configs[idx_map[args.only]]]

    run_training(configs)
