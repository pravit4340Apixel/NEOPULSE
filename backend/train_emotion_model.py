"""
train_emotion_model.py
----------------------
CUDA training script for the EmotionNet temporal model.

Datasets (free):
  RAF-DB:    http://www.whdeng.cn/RAF/model1.html      (~15k images, 7 classes)
  AffectNet: http://mohammadmahoor.com/affectnet/       (~450k images)
  AVEC 2019: https://sites.google.com/view/avec2019     (depression/anxiety)

Our 7 emotions map roughly to RAF-DB 7 basic emotions:
  RAF-DB:  Surprise, Fear, Disgust, Happy, Sad, Angry, Neutral
  Ours:    anxious, anxious, stressed, joy, fatigued, stressed, calm/focused

This script:
  1. Loads image dataset
  2. Runs MediaPipe on each image to extract 68-dim features
  3. Synthesizes temporal sequences (15-frame windows) from single frames
     using augmentation (small random perturbations)
  4. Trains EmotionNet on CUDA
  5. Saves emotion_model.pt → drop in backend root

Usage:
  python train_emotion_model.py --dataset raf-db --data_dir ./RAF-DB/basic/
  python train_emotion_model.py --dataset affectnet --data_dir ./AffectNet/
  python train_emotion_model.py --demo    # trains on synthetic data (no download needed)
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent))
from emotion_engine import EmotionNet, FEATURE_DIM, EMOTIONS, DEVICE

# ── Label mappings ─────────────────────────────────────────────────────────────
# RAF-DB 7-class label → our emotion index
# RAF-DB: 1=Surprise, 2=Fear, 3=Disgust, 4=Happy, 5=Sad, 6=Anger, 7=Neutral
RAF_DB_TO_OURS = {
    1: EMOTIONS.index("anxious"),     # surprise → anxious (physiological overlap)
    2: EMOTIONS.index("anxious"),     # fear     → anxious
    3: EMOTIONS.index("stressed"),    # disgust  → stressed proxy
    4: EMOTIONS.index("joy"),         # happy    → joy
    5: EMOTIONS.index("fatigued"),    # sad      → fatigued proxy
    6: EMOTIONS.index("stressed"),    # anger    → stressed
    7: EMOTIONS.index("calm"),        # neutral  → calm
}


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════════

class EmotionSequenceDataset(Dataset):
    """
    Wraps facial landmark features into temporal sequences.
    
    For real training: extract features from images using MediaPipe first,
    then save as numpy arrays. This dataset loads those arrays.
    
    For demo: generates synthetic sequences with class-specific patterns.
    """

    SEQ_LEN = 15

    def __init__(self, features_path: str = None, synthetic: bool = False,
                 n_synthetic: int = 5000):
        self.sequences = []
        self.labels    = []

        if synthetic or features_path is None:
            self._generate_synthetic(n_synthetic)
        else:
            self._load_from_disk(features_path)

    def _generate_synthetic(self, n: int):
        """
        Generate synthetic landmark feature sequences for demo training.
        Each emotion has characteristic patterns in the 68-dim feature space.
        """
        print(f"Generating {n} synthetic training samples...")

        emotion_priors = {
            # (mean_vector_modifier, noise_scale)
            "calm":         (lambda f: f * 0.9,  0.05),
            "focused":      (lambda f: f * 1.0,  0.08),
            "stressed":     (lambda f: f * 1.2,  0.15),
            "anxious":      (lambda f: f * 1.15, 0.20),
            "fatigued":     (lambda f: f * 0.7,  0.10),
            "joy":          (lambda f: f * 1.1,  0.12),
            "dissociation": (lambda f: f * 0.6,  0.25),
        }

        per_class = n // len(EMOTIONS)
        for label_idx, emotion in enumerate(EMOTIONS):
            modifier, noise = emotion_priors[emotion]
            base = np.random.randn(FEATURE_DIM).astype(np.float32) * 0.5

            for _ in range(per_class):
                seq = []
                frame_base = modifier(base.copy())
                for t in range(self.SEQ_LEN):
                    frame = frame_base + np.random.randn(FEATURE_DIM).astype(np.float32) * noise
                    # Add temporal trend (emotions evolve over time)
                    frame += np.sin(t / self.SEQ_LEN * np.pi) * 0.05
                    seq.append(frame)

                self.sequences.append(np.stack(seq))   # (SEQ_LEN, FEATURE_DIM)
                self.labels.append(label_idx)

        print(f"Generated {len(self.sequences)} sequences, {len(EMOTIONS)} classes")

    def _load_from_disk(self, features_path: str):
        """Load pre-extracted landmark features from disk."""
        features_path = Path(features_path)
        for label_idx, emotion in enumerate(EMOTIONS):
            emotion_dir = features_path / emotion
            if not emotion_dir.exists():
                continue
            for feat_file in emotion_dir.glob("*.npy"):
                feat = np.load(str(feat_file))   # (FEATURE_DIM,)
                # Synthesize temporal sequence with small perturbations
                seq = np.stack([
                    feat + np.random.randn(FEATURE_DIM).astype(np.float32) * 0.05
                    for _ in range(self.SEQ_LEN)
                ])
                self.sequences.append(seq)
                self.labels.append(label_idx)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx],    dtype=torch.long),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════════════

def train(args):
    print(f"\n{'='*60}")
    print(f"  EmotionNet Training")
    print(f"  Device:   {DEVICE}")
    print(f"  CUDA:     {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU:      {torch.cuda.get_device_name(0)}")
        print(f"  VRAM:     {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"{'='*60}\n")

    # ── Dataset ────────────────────────────────────────────────────────────────
    dataset = EmotionSequenceDataset(
        features_path=args.features_dir if not args.demo else None,
        synthetic=args.demo,
        n_synthetic=args.n_synthetic,
    )

    # Train/val split
    n_val    = int(len(dataset) * 0.15)
    n_train  = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    print(f"Train samples: {n_train}  |  Val samples: {n_val}")
    print(f"Batch size:    {args.batch_size}  |  Epochs: {args.epochs}\n")

    # ── Model ──────────────────────────────────────────────────────────────────
    model = EmotionNet().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"EmotionNet parameters: {n_params:,}")

    # ── Optimizer & Scheduler ──────────────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
        pct_start=0.1,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Mixed precision (only on CUDA)
    use_amp = DEVICE == "cuda"
    scaler  = GradScaler() if use_amp else None

    # ── Training loop ──────────────────────────────────────────────────────────
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        # ── Train ──────────────────────────────────────────────────────────────
        model.train()
        train_loss = train_correct = train_total = 0

        t0 = time.time()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()

            if use_amp:
                with autocast():
                    probs, _ = model(batch_x)
                    loss = criterion(probs, batch_y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                probs, _ = model(batch_x)
                loss = criterion(probs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            train_loss    += loss.item() * batch_x.size(0)
            train_correct += (probs.argmax(1) == batch_y).sum().item()
            train_total   += batch_x.size(0)

        # ── Validate ───────────────────────────────────────────────────────────
        model.eval()
        val_loss = val_correct = val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                probs, _ = model(batch_x)
                loss = criterion(probs, batch_y)
                val_loss    += loss.item() * batch_x.size(0)
                val_correct += (probs.argmax(1) == batch_y).sum().item()
                val_total   += batch_x.size(0)

        t_loss = train_loss / train_total
        t_acc  = train_correct / train_total * 100
        v_loss = val_loss / val_total
        v_acc  = val_correct / val_total * 100
        elapsed = time.time() - t0

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {t_acc:.1f}% loss={t_loss:.4f} | "
              f"Val: {v_acc:.1f}% loss={v_loss:.4f} | "
              f"{elapsed:.1f}s | LR={scheduler.get_last_lr()[0]:.2e}")

        # Save best model
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), args.output)
            print(f"  → Saved best model (val_acc={v_acc:.1f}%)")

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.1f}%")
    print(f"Model saved to: {args.output}")
    print("\nDrop emotion_model.pt in your backend root directory.")
    print("The EmotionEngine will auto-load it on next startup.\n")

    return history


# ── Feature extraction helper (run once before training with real data) ────────
def extract_features_from_dataset(images_dir: str, output_dir: str):
    """
    Pre-process: run MediaPipe on a folder of images, save 68-dim feature arrays.
    
    Folder structure expected:
      images_dir/
        calm/         ← folder name = emotion label
          img001.jpg
          img002.jpg
          ...
        stressed/
          ...
    
    Run this ONCE before training to create the features_dir.
    Then pass features_dir to EmotionSequenceDataset.
    """
    try:
        import mediapipe as mp
        import cv2
    except ImportError:
        print("Install: pip install mediapipe opencv-python-headless")
        return

    from emotion_engine import extract_features

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        min_detection_confidence=0.5,
    )

    images_dir = Path(images_dir)
    output_dir = Path(output_dir)

    total_processed = total_failed = 0

    for emotion_dir in images_dir.iterdir():
        if not emotion_dir.is_dir():
            continue
        emotion = emotion_dir.name
        out_emotion_dir = output_dir / emotion
        out_emotion_dir.mkdir(parents=True, exist_ok=True)

        for img_path in emotion_dir.glob("*.jpg"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if not results.multi_face_landmarks:
                total_failed += 1
                continue

            landmarks = results.multi_face_landmarks[0].landmark
            features  = extract_features(landmarks)
            if features is None:
                total_failed += 1
                continue

            out_path = out_emotion_dir / (img_path.stem + ".npy")
            np.save(str(out_path), features)
            total_processed += 1

    face_mesh.close()
    print(f"Extracted features: {total_processed} success, {total_failed} failed")
    print(f"Features saved to: {output_dir}")


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EmotionNet")
    parser.add_argument("--demo",         action="store_true",     help="Use synthetic data (no dataset needed)")
    parser.add_argument("--features_dir", type=str, default=None,  help="Path to pre-extracted features dir")
    parser.add_argument("--epochs",       type=int, default=30,    help="Training epochs")
    parser.add_argument("--batch_size",   type=int, default=64,    help="Batch size")
    parser.add_argument("--lr",           type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--n_synthetic",  type=int, default=7000,  help="Synthetic samples (demo mode)")
    parser.add_argument("--output",       type=str, default="emotion_model.pt", help="Output model path")
    parser.add_argument("--extract_features", action="store_true", help="Run feature extraction first")
    parser.add_argument("--images_dir",   type=str, default=None)
    args = parser.parse_args()

    if args.extract_features:
        if not args.images_dir or not args.features_dir:
            print("Provide --images_dir and --features_dir for feature extraction")
        else:
            extract_features_from_dataset(args.images_dir, args.features_dir)
    else:
        history = train(args)
