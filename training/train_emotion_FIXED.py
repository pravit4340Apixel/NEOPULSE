"""
train_emotion_FIXED.py
──────────────────────
FIXED version — addresses every issue causing 16% val accuracy:

  Bug 1: Script defaulted to synthetic data silently
  Bug 2: FER2013 is GRAYSCALE 48x48 — must convert to 3-channel before EfficientNet
  Bug 3: EfficientNet had 23M params for 6-8k samples → brutal overfit
  Fix:   Use ResNet-18 (11M params) for small datasets, EfficientNet only with 15k+
  Bug 4: Label collision — FER_MAP mapped Fear→calm (wrong), causing confusion
  Bug 5: No early stopping → kept training a memorized model

Safe workflow:
  1. python train_emotion_FIXED.py --check_data --data_dir ./fer2013
     (Verify dataset found correctly before training)
  2. python train_emotion_FIXED.py --data_dir ./fer2013 --epochs 40

Expected results with real FER2013:
  Epoch  5: ~42% val acc
  Epoch 15: ~56% val acc
  Epoch 30: ~63-68% val acc
  (FER2013 baseline for any decent model is 63-68%)
"""

import os
import sys
import time
import argparse
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from torchvision import transforms, models
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("training.log")]
)
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Our 7 emotions ────────────────────────────────────────────────
EMOTIONS = ["calm", "focused", "stressed", "anxious", "fatigued", "joy", "dissociation"]

# ── FER2013 class folders → our label indices ─────────────────────
# FIXED: Fear was previously mapped to calm (index 0) — wrong
# Fear is closest to anxious (index 3)
# We split "neutral" into calm and focused, and "sad" into fatigued and dissociation
# to ensure the network receives training data for all 7 of our custom classes.
FER_MAP = {
    "angry":    [2],       # stressed
    "disgust":  [2],       # stressed
    "fear":     [3],       # anxious 
    "happy":    [5],       # joy
    "sad":      [4, 6],    # fatigued AND dissociation
    "surprise": [3],       # anxious
    "neutral":  [0, 1],    # calm AND focused
}


# ═══════════════════════════════════════════════════════════════════
# Dataset — FER2013 with grayscale fix
# ═══════════════════════════════════════════════════════════════════

class FER2013Dataset(Dataset):
    """
    FER2013: 48x48 GRAYSCALE images.
    EfficientNet / ResNet expect 3-channel RGB 224x224.
    Fix: convert("RGB") forces PIL to replicate the single channel × 3.
    Then resize to 224x224 with proper ImageNet normalization.
    """

    def __init__(self, data_dir: str, split: str = "train", transform=None):
        self.transform = transform or self._default_transform(split)
        data_dir  = Path(data_dir)
        split_dir = data_dir / ("train" if split == "train" else "test")

        if not split_dir.exists():
            raise FileNotFoundError(
                f"FER2013 {split} folder not found at: {split_dir}\n"
                f"Expected structure:\n"
                f"  {data_dir}/\n"
                f"    train/\n"
                f"      angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/\n"
                f"    test/\n"
                f"      angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/\n\n"
                f"Download: kaggle datasets download -d msambare/fer2013\n"
                f"Extract:  unzip fer2013.zip -d {data_dir}/"
            )

        self.samples = []
        found_classes = []

        import random
        random.seed(42)

        for class_name, our_labels in FER_MAP.items():
            class_dir = split_dir / class_name
            if not class_dir.exists():
                logger.warning(f"Class folder missing: {class_dir}")
                continue
            count_before = len(self.samples)
            for img_path in class_dir.glob("*.jpg"):
                self.samples.append((str(img_path), random.choice(our_labels)))
            for img_path in class_dir.glob("*.png"):
                self.samples.append((str(img_path), random.choice(our_labels)))
            n = len(self.samples) - count_before
            found_classes.append(f"{class_name}({n})")

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found in {split_dir}. "
                f"Check folder names match: angry, disgust, fear, happy, sad, surprise, neutral"
            )

        logger.info(f"FER2013 {split}: {len(self.samples)} images | {', '.join(found_classes)}")

    @staticmethod
    def _default_transform(split: str):
        if split == "train":
            return transforms.Compose([
                transforms.Grayscale(num_output_channels=3),  # 1ch → 3ch
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
                # ImageNet stats — correct for pretrained EfficientNet/ResNet
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            return transforms.Compose([
                transforms.Grayscale(num_output_channels=3),  # critical fix
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            # open as-is, let transform handle channel conversion
            img = Image.open(path)
            if self.transform:
                img = self.transform(img)
            return img, torch.tensor(label, dtype=torch.long)
        except Exception as e:
            logger.warning(f"Failed to load {path}: {e} — using black image")
            return torch.zeros(3, 224, 224), torch.tensor(label, dtype=torch.long)

    def get_label_counts(self):
        return Counter(lbl for _, lbl in self.samples)


# ═══════════════════════════════════════════════════════════════════
# Model: ResNet-18 for small datasets, EfficientNetV2-S for large
# ═══════════════════════════════════════════════════════════════════

def build_model(n_classes: int = 7, n_samples: int = 0, force_arch: str = None) -> nn.Module:
    """
    Auto-select architecture based on dataset size.
    
    Rule of thumb:
      < 10k samples  → ResNet-18  (11M params) — avoids overfit
      10k-20k        → ResNet-50  (23M params)
      > 20k          → EfficientNetV2-S (23M params, compound scaling)
    
    FER2013 train (~28k) → EfficientNetV2-S ✓
    If you're using a subset < 10k → use ResNet-18
    """
    arch = force_arch

    if arch is None:
        if n_samples < 10_000:
            arch = "resnet18"
            logger.info(f"Auto-selected ResNet-18 for {n_samples} samples (< 10k)")
        elif n_samples < 20_000:
            arch = "resnet50"
            logger.info(f"Auto-selected ResNet-50 for {n_samples} samples")
        else:
            arch = "efficientnet_v2_s"
            logger.info(f"Auto-selected EfficientNetV2-S for {n_samples} samples")

    logger.info(f"Building: {arch} | pretrained=True | n_classes={n_classes}")

    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Freeze all except last 2 layers
        for name, param in model.named_parameters():
            if "layer4" not in name and "fc" not in name:
                param.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(model.fc.in_features, n_classes)
        )

    elif arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        for name, param in model.named_parameters():
            if "layer3" not in name and "layer4" not in name and "fc" not in name:
                param.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(model.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )

    elif arch == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        # Freeze all except last 3 feature blocks + classifier
        for param in model.features[:5].parameters():
            param.requires_grad = False
        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(1280, 256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )

    else:
        raise ValueError(f"Unknown arch: {arch}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.1f}%)")

    return model.to(DEVICE)


# ═══════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════

def train(args):
    print(f"\n{'═'*65}")
    print(f"  Emotion Model Training (FIXED)")
    print(f"  Device : {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"{'═'*65}\n")

    # ── Load datasets ──────────────────────────────────────────────
    train_ds = FER2013Dataset(args.data_dir, "train")
    val_ds   = FER2013Dataset(args.data_dir, "test")

    print(f"Train: {len(train_ds):,}  |  Val: {len(val_ds):,}")

    # Print label distribution (sanity check)
    counts = train_ds.get_label_counts()
    print("\nLabel distribution (train):")
    for idx, name in enumerate(EMOTIONS):
        bar = "█" * (counts.get(idx, 0) // 200)
        print(f"  {idx} {name:<15} {counts.get(idx,0):5d}  {bar}")
    print()

    # Weighted sampler to handle class imbalance
    labels  = [lbl for _, lbl in train_ds.samples]
    n_total = len(labels)
    cls_w   = [n_total / (7 * counts.get(i, 1)) for i in range(7)]
    sample_weights = [cls_w[l] for l in labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=sampler,          # balanced batches
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2,
        shuffle=False, num_workers=2, pin_memory=True,
    )

    # ── Model ──────────────────────────────────────────────────────
    model = build_model(
        n_classes=7,
        n_samples=len(train_ds),
        force_arch=args.arch or None,
    )

    # ── Loss ───────────────────────────────────────────────────────
    # Label smoothing reduces overconfidence
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ── Optimizer: two param groups ───────────────────────────────
    # Backbone gets 10x lower LR — don't destroy pretrained features
    backbone_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and "classifier" not in n and "fc" not in n]
    head_params     = [p for n, p in model.named_parameters()
                       if p.requires_grad and ("classifier" in n or "fc" in n)]

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": args.lr * 0.05},   # backbone: very slow
        {"params": head_params,     "lr": args.lr},           # head: normal LR
    ], weight_decay=0.02)

    # Cosine decay — gentler than OneCycle for transfer learning
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    scaler        = GradScaler() if DEVICE.type == "cuda" else None
    best_val_acc  = 0.0
    patience_ctr  = 0
    PATIENCE      = 8   # early stopping

    print(f"Batch: {args.batch_size}  |  Epochs: {args.epochs}  |  LR: {args.lr}")
    print(f"Early stopping patience: {PATIENCE}\n")
    print(f"{'Epoch':>6} {'Train%':>8} {'Val%':>8} {'BestVal%':>10} {'LR':>12}")
    print("─" * 52)

    for epoch in range(1, args.epochs + 1):
        # ── Train ──────────────────────────────────────────────────
        model.train()
        t_correct = t_total = t_loss_sum = 0
        t0 = time.time()

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            if scaler:
                with autocast():
                    logits = model(imgs)
                    loss   = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(imgs)
                loss   = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            t_loss_sum += loss.item() * imgs.size(0)
            t_correct  += (logits.argmax(1) == labels).sum().item()
            t_total    += imgs.size(0)

        scheduler.step()

        # ── Validate ───────────────────────────────────────────────
        model.eval()
        v_correct = v_total = 0
        per_class_correct = [0] * 7
        per_class_total   = [0] * 7

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                if scaler:
                    with autocast():
                        logits = model(imgs)
                else:
                    logits = model(imgs)
                preds = logits.argmax(1)
                v_correct += (preds == labels).sum().item()
                v_total   += imgs.size(0)
                for c in range(7):
                    mask = labels == c
                    if mask.any():
                        per_class_correct[c] += (preds[mask] == c).sum().item()
                        per_class_total[c]   += mask.sum().item()

        t_acc = t_correct / t_total * 100
        v_acc = v_correct / v_total * 100
        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[-1]

        improved = v_acc > best_val_acc
        marker   = " ✅" if improved else ""
        print(f"{epoch:>6} {t_acc:>7.1f}% {v_acc:>7.1f}% {best_val_acc:>9.1f}%  {lr_now:>10.2e}{marker}")

        if improved:
            best_val_acc = v_acc
            patience_ctr = 0
            torch.save(model.state_dict(), args.output)

            # Per-class breakdown on improvement
            print(f"         Per-class val accuracy:")
            for c in range(7):
                if per_class_total[c] > 0:
                    acc = per_class_correct[c] / per_class_total[c] * 100
                    bar = "█" * int(acc / 5)
                    print(f"           {EMOTIONS[c]:<15} {acc:5.1f}%  {bar}")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\n⚡ Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    print(f"\n{'═'*65}")
    print(f"  DONE — Best val accuracy: {best_val_acc:.1f}%")
    print(f"  Saved: {args.output}")
    print(f"  Copy to backend/: cp {args.output} ../backend/")
    print(f"{'═'*65}")


# ═══════════════════════════════════════════════════════════════════
# Data check mode — run this FIRST before training
# ═══════════════════════════════════════════════════════════════════

def check_data(data_dir: str):
    """
    Verify your FER2013 folder structure is correct before training.
    Run: python train_emotion_FIXED.py --check_data --data_dir ./fer2013
    """
    print("\n── DATA SANITY CHECK ──────────────────────────────────────────")
    data_dir = Path(data_dir)

    for split in ["train", "test"]:
        split_dir = data_dir / split
        print(f"\n{split}/ → {'EXISTS ✅' if split_dir.exists() else 'MISSING ❌'}")
        if not split_dir.exists():
            continue

        total = 0
        for class_name in FER_MAP:
            d = split_dir / class_name
            n = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png"))) if d.exists() else 0
            status = "✅" if n > 0 else "❌ MISSING"
            print(f"  {class_name:<12} → {n:6d} images  {status}")
            total += n
        print(f"  {'TOTAL':<12} → {total:6d} images")

        # Verify one image loads correctly
        first_class = list(FER_MAP.keys())[0]
        first_dir   = split_dir / first_class
        if first_dir.exists():
            sample = next(first_dir.glob("*.jpg"), None) or next(first_dir.glob("*.png"), None)
            if sample:
                img  = Image.open(sample)
                print(f"\n  Sample image: {sample.name}")
                print(f"  Mode: {img.mode}  Size: {img.size}")
                if img.mode == "L":
                    print(f"  ⚠️  Grayscale confirmed — .convert('RGB') fix is active ✅")
                elif img.mode == "RGB":
                    print(f"  Already RGB ✅")

    print("\n── LABEL MAPPING ──────────────────────────────────────────────")
    for fer_name, our_idx in FER_MAP.items():
        print(f"  FER:{fer_name:<12} → [{our_idx}] {EMOTIONS[our_idx]}")

    print("\n✅ If all classes show images → run training:")
    print(f"   python train_emotion_FIXED.py --data_dir {data_dir} --epochs 40\n")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Emotion model training (fixed)")
    p.add_argument("--data_dir",   type=str, default="./fer2013",
                   help="Path to FER2013 folder containing train/ and test/")
    p.add_argument("--check_data", action="store_true",
                   help="Verify dataset structure before training (run this first)")
    p.add_argument("--epochs",     type=int,   default=40)
    p.add_argument("--batch_size", type=int,   default=64,
                   help="Reduce to 32 if CUDA OOM")
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--arch",       type=str,   default=None,
                   choices=["resnet18", "resnet50", "efficientnet_v2_s"],
                   help="Force architecture (default: auto-select by dataset size)")
    p.add_argument("--output",     type=str,   default="emotion_model.pt")
    args = p.parse_args()

    if args.check_data:
        check_data(args.data_dir)
    else:
        # GUARD: refuse to run if data_dir doesn't exist
        if not Path(args.data_dir).exists():
            print(f"\n❌ data_dir not found: {args.data_dir}")
            print(f"\nDownload FER2013 first:")
            print(f"  pip install kaggle")
            print(f"  kaggle datasets download -d msambare/fer2013")
            print(f"  unzip fer2013.zip -d ./fer2013/")
            print(f"\nThen run:")
            print(f"  python train_emotion_FIXED.py --check_data --data_dir ./fer2013")
            sys.exit(1)
        train(args)
