"""
train_extended.py
-----------------
Runs MindCast TFT + Drug GNN sequentially with extended configs.
Target GPU time: ~30-40 min on RTX 3050 6GB.

MindCast:  150 epochs, 20,000 synthetic sequences -> ~18-22 min
Drug GNN:  250 epochs, 800 negatives -> ~12-16 min

Usage:
    python train_extended.py
"""

import sys
import time
import warnings
import logging
import subprocess
import argparse
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

TRAINING_DIR = Path(__file__).parent


# #####################################################################
# MindCast TFT - Extended Training
# #####################################################################
# Changes vs demo:
#   * n_synthetic: 6000 -> 20,000 (3.3x more sequences)
#   * epochs:      40   -> 150    (3.75x more training)
#   * batch_size:  128  -> 256    (fills VRAM better)
#   * lr:          1e-3 -> 1.5e-3 (slightly more aggressive w/ larger batch)
# #####################################################################

MINDCAST_CMD = [
    sys.executable, "train_mindcast.py",
    "--demo",
    "--n_synthetic", "20000",
    "--epochs",      "150",
    "--batch_size",  "256",
    "--lr",          "0.0015",
    "--output",      "mindcast_model.pt",
]

# #####################################################################
# Drug Interaction GNN - Extended Training
# #####################################################################
# Changes vs demo:
#   * negatives: 300 -> 1200  (4x more negative edge samples -> better boundaries)
#   * epochs:     60 -> 250   (deep convergence on the small graph)
#   * batch_size: 32 -> 64
#   * lr:         1e-3 unchanged (OneCycleLR handles this)
# #####################################################################

DRUG_CMD = [
    sys.executable, "train_drug_gnn.py",
    "--demo",
    "--negatives",   "1200",
    "--epochs",      "250",
    "--batch_size",  "64",
    "--lr",          "1e-3",
    "--output",      "drug_gnn.pt",
]


def banner(title, subtitle=""):
    print(f"\n{'#'*65}")
    print(f"  {title}")
    if subtitle:
        print(f"  {subtitle}")
    print(f"{'#'*65}\n")


def run_and_stream(cmd, label):
    """Run subprocess and stream output line by line."""
    banner(label)
    t0 = time.time()

    proc = subprocess.Popen(
        cmd,
        cwd=str(TRAINING_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    for line in iter(proc.stdout.readline, ""):
        print(line, end="", flush=True)

    proc.wait()
    elapsed = time.time() - t0
    status  = "[OK]" if proc.returncode == 0 else "[FAIL]"
    print(f"\n{status} {label} finished in {elapsed/60:.1f} min\n")
    return proc.returncode == 0, elapsed


if __name__ == "__main__":
    import torch
    print(f"\n{'-'*65}")
    print(f"  NeoPulse Extended Model Training")
    print(f"  Device : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"{'-'*65}")
    print(f"  Plan:")
    print(f"    1. MindCast TFT  - 150 epochs x 20k sequences -> ~18-22 min")
    print(f"    2. Drug GNN      - 250 epochs x 1.2k neg samples -> ~12-16 min")
    print(f"    Total estimated  : ~30-40 min\n")

    results = []
    total_t0 = time.time()

    ok1, t1 = run_and_stream(
        MINDCAST_CMD,
        "MindCast TFT  [150 epochs - 20k sequences - batch=256]"
    )
    results.append(("MindCast TFT", ok1, t1))

    ok2, t2 = run_and_stream(
        DRUG_CMD,
        "Drug Interaction GNN  [250 epochs - 1200 negatives - batch=64]"
    )
    results.append(("Drug GNN", ok2, t2))

    # -- Summary ----------------------------------------------------
    total = time.time() - total_t0
    print(f"\n{'-'*65}")
    print(f"  ALL DONE - {total/60:.1f} min total")
    print(f"{'-'*65}")
    for name, ok, t in results:
        mark = "[OK]" if ok else "[FAIL]"
        print(f"  {mark}  {name:<30} {t/60:.1f} min")

    print(f"\n  Next: copy weights to backend/")
    print(f"    Copy-Item mindcast_model.pt, drug_gnn.pt -Destination ..\\backend\\")
    print(f"{'-'*65}")
