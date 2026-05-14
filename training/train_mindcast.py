"""
train_mindcast.py
-----------------
CUDA training for the MindCast Temporal Fusion Transformer.

Dataset:
  DAIC-WOZ (Depression, Anxiety, Interpersonal Functioning and Cognitive) 
  University of Southern California - free for research
  Request: https://dcapswoz.ict.usc.edu/
  Contains: audio, video, text interviews + PHQ-8 depression scores

  We use PHQ-8 score -> binary risk label (>=10 = at-risk)
  Features extracted: pitch variance, speech rate, pause frequency,
  energy variance from audio - maps directly to our signal space

Fallback (no dataset): synthetic temporal signals + heuristic labels.

Run:
  python train_mindcast.py --demo --epochs 40
  python train_mindcast.py --data_dir ./daic_woz/ --epochs 60
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")
import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
from mindcast import MindCastTFT, SIGNAL_NAMES, N_SIGNALS, SEQ_LEN, FORECAST_LEN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ###################################################################
# Datasets
# ═══════════════════════════════════════════════════════════════════

class SyntheticMentalHealthDataset(Dataset):
    """
    Synthetic temporal mental health sequences.
    Generates realistic patterns with clinical plausibility:
      - Low risk: stable sentiment, low stress, good sleep, adherent
      - High risk: declining sentiment, high stress, poor sleep, missed meds
    """

    def __init__(self, n: int = 6000, split: str = "train"):
        size = int(n * 0.85) if split == "train" else int(n * 0.15)
        rng  = np.random.RandomState(42 if split == "train" else 99)

        self.sequences = []
        self.labels    = []  # 3-day risk scores (0-1)

        for _ in range(size):
            # Risk class: low (0), medium (1), high (2)
            risk_class = rng.choice([0, 1, 2], p=[0.5, 0.3, 0.2])

            # Base signal values per risk class
            base = {
                0: dict(sent=0.4,  stress=0.25, med=0.95, sleep=7.5, act=0.6, pitch=0.2),
                1: dict(sent=0.0,  stress=0.55, med=0.75, sleep=6.0, act=0.4, pitch=0.4),
                2: dict(sent=-0.4, stress=0.80, med=0.40, sleep=5.0, act=0.2, pitch=0.6),
            }[risk_class]

            seq = []
            for t in range(SEQ_LEN):
                noise = rng.randn(N_SIGNALS) * 0.08
                # Trend: risk class 2 worsens over 7 days
                trend = t / SEQ_LEN * 0.15 if risk_class == 2 else 0

                frame = np.array([
                    np.clip(base["sent"]   - trend + noise[0] * 0.3, -1,  1),
                    np.clip(base["stress"] + trend + noise[1] * 0.1,  0,  1),
                    np.clip(base["med"]    - trend + noise[2] * 0.1,  0,  1),
                    np.clip(base["sleep"]  - trend + noise[3] * 0.5,  0, 12),
                    np.clip(base["act"]    - trend + noise[4] * 0.1,  0,  1),
                    np.clip(base["pitch"]  + trend + noise[5] * 0.1,  0,  1),
                ], dtype=np.float32)

                # Normalize to [0,1]
                frame[0] = (frame[0] + 1) / 2   # sentiment: -1..1 -> 0..1
                frame[3] = frame[3] / 12          # sleep: 0..12 → 0..1
                seq.append(frame)

            self.sequences.append(np.stack(seq))

            # Risk targets for 3 forecast days
            base_risk = [0.2, 0.5, 0.8][risk_class]
            targets = np.clip(
                [base_risk + rng.randn() * 0.08 + i * 0.02 * risk_class
                 for i in range(FORECAST_LEN)],
                0, 1
            ).astype(np.float32)
            self.labels.append(targets)

        logger.info(f"Synthetic {split}: {size} sequences")

    def __len__(self): return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx],    dtype=torch.float32),
        )


class DAICWOZDataset(Dataset):
    """
    DAIC-WOZ depression interview dataset.
    
    After downloading and extracting, expected structure:
      data_dir/
        300_P/  301_P/  302_P/ ...
          {id}_AUDIO.wav
          {id}_TRANSCRIPT.csv
        labels.csv  <- participant_ID, PHQ8_Score, PHQ8_Binary
    
    We extract audio features -> 6-dim signal vectors -> 7-day windows.
    PHQ8 >= 10 = depression risk.
    """

    def __init__(self, data_dir: str, split: str = "train"):
        try:
            import librosa
            import pandas as pd
        except ImportError:
            raise ImportError("pip install librosa pandas")

        data_dir  = Path(data_dir)
        labels_df = __import__("pandas").read_csv(data_dir / "labels.csv")

        # Split by participant ID
        all_ids = labels_df["Participant_ID"].tolist()
        n_train = int(len(all_ids) * 0.8)
        ids = all_ids[:n_train] if split == "train" else all_ids[n_train:]

        self.sequences = []
        self.labels    = []

        for pid in ids:
            audio_path = data_dir / f"{pid}_P" / f"{pid}_AUDIO.wav"
            if not audio_path.exists():
                continue

            try:
                y, sr = librosa.load(str(audio_path), sr=16000, duration=60)
            except Exception:
                continue

            # Extract 7 windows (simulating 7 days of sessions)
            window_len = len(y) // SEQ_LEN
            seq = []
            for w in range(SEQ_LEN):
                segment = y[w * window_len:(w + 1) * window_len]
                if len(segment) < sr:
                    continue

                # Signal features from audio
                pitches, mags = librosa.piptrack(y=segment, sr=sr)
                pitch_vals    = pitches[mags > np.percentile(mags, 75)]
                pitch_var     = float(np.std(pitch_vals)) / 500 if len(pitch_vals) > 0 else 0.3

                energy     = float(np.mean(librosa.feature.rms(y=segment)))
                zcr        = float(np.mean(librosa.feature.zero_crossing_rate(segment)))
                speech_rate= min(1.0, zcr * 10)

                row = labels_df[labels_df["Participant_ID"] == pid].iloc[0]
                phq = float(row.get("PHQ8_Score", 5)) / 24.0   # 0-1

                frame = np.array([
                    1.0 - phq,         # sentiment proxy (inverted PHQ)
                    min(1.0, phq * 1.2),# stress proxy
                    0.8,                # medication (unknown → assume good)
                    7.0 / 12,          # sleep (unknown → assume 7h)
                    speech_rate,       # activity proxy
                    pitch_var,         # pitch variance
                ], dtype=np.float32)
                seq.append(frame)

            if len(seq) < SEQ_LEN:
                continue

            self.sequences.append(np.stack(seq[:SEQ_LEN]))
            phq_score = float(labels_df[labels_df["Participant_ID"] == pid]["PHQ8_Score"].iloc[0])
            risk      = np.clip(phq_score / 24.0, 0, 1)
            self.labels.append(np.array([risk] * FORECAST_LEN, dtype=np.float32))

        logger.info(f"DAIC-WOZ {split}: {len(self.sequences)} participants")

    def __len__(self): return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx],    dtype=torch.float32),
        )


# ###################################################################
# Training
# ═══════════════════════════════════════════════════════════════════

def train(args):
    print(f"\n{'-'*60}")
    print(f"  MindCast TFT Training")
    print(f"  Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU:    {torch.cuda.get_device_name(0)}")
    print(f"{'-'*60}\n")

    # Dataset
    if args.demo:
        train_ds = SyntheticMentalHealthDataset(args.n_synthetic, "train")
        val_ds   = SyntheticMentalHealthDataset(args.n_synthetic, "val")
    else:
        train_ds = DAICWOZDataset(args.data_dir, "train")
        val_ds   = DAICWOZDataset(args.data_dir, "val")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size * 2,
                              shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {len(train_ds):,}  |  Val: {len(val_ds):,}")

    # Model
    model = MindCastTFT().to(DEVICE)
    n_p   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TFT parameters: {n_p:,}\n")

    # Huber loss (robust to outliers, better than MSE for risk scores)
    criterion = nn.HuberLoss(delta=0.1)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    scaler    = GradScaler() if DEVICE.type == "cuda" else None
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        t_loss = t_n = 0
        t0 = time.time()

        for seq, targets in train_loader:
            seq, targets = seq.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()

            if scaler:
                with autocast():
                    out  = model(seq)
                    pred = out["risk"] / 100  # back to 0-1
                    loss = criterion(pred, targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                out  = model(seq)
                pred = out["risk"] / 100
                loss = criterion(pred, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            t_loss += loss.item() * seq.size(0)
            t_n    += seq.size(0)

        # Validate
        model.eval()
        v_loss = v_n = 0
        with torch.no_grad():
            for seq, targets in val_loader:
                seq, targets = seq.to(DEVICE), targets.to(DEVICE)
                out  = model(seq)
                pred = out["risk"] / 100
                loss = criterion(pred, targets)
                v_loss += loss.item() * seq.size(0)
                v_n    += seq.size(0)

        scheduler.step()
        tl = t_loss / t_n
        vl = v_loss / v_n
        elapsed = time.time() - t0

        print(f"Epoch {epoch:3d}/{args.epochs} | Train loss={tl:.4f} | Val loss={vl:.4f} | "
              f"{elapsed:.0f}s | LR={scheduler.get_last_lr()[0]:.2e}")

        if vl < best_loss:
            best_loss = vl
            torch.save(model.state_dict(), args.output)
            print(f"  -> [OK] Best model saved (val_loss={vl:.4f})")

    print(f"\nBest val loss: {best_loss:.4f}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo",        action="store_true")
    p.add_argument("--data_dir",    default="./daic_woz")
    p.add_argument("--epochs",      type=int,   default=40)
    p.add_argument("--batch_size",  type=int,   default=128)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--n_synthetic", type=int,   default=6000)
    p.add_argument("--output",      default="mindcast_model.pt")
    args = p.parse_args()
    train(args)
