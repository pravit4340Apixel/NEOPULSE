"""
train_drug_gnn.py
-----------------
CUDA training for the Drug Interaction GraphSAGE model.

Dataset:
  DrugBank Open Data (free, no registration for open subset):
    https://go.drugbank.com/releases/latest#open-data
    Download: drugbank_open.xml (~50MB)
  
  TWOSIDES (drug-drug adverse effects):
    http://tatonettilab.org/resources/tatonetti-stm.html
    Contains 59k drug pairs x 1300 side effects

Run:
  # Demo (no dataset):
  python train_drug_gnn.py --demo

  # With DrugBank XML:
  python train_drug_gnn.py --drugbank_xml ./drugbank_open.xml
"""

import sys
import time
import argparse
import warnings
warnings.filterwarnings("ignore")
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
from drug_gnn import DrugInteractionGNN, DrugGraph, INTERACTIONS, DRUG_DATABASE, DEVICE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ###################################################################
# Dataset: edge-level interaction classification
# ═══════════════════════════════════════════════════════════════════

class DrugInteractionDataset(Dataset):
    """
    Each sample: (node_features, edge_index, src_idx, dst_idx) -> severity label
    Uses our curated 45 interactions + augmented negative samples.
    """

    def __init__(self, graph: DrugGraph, augment_negatives: int = 200,
                 split: str = "train"):
        self.graph = graph
        self.x     = graph.node_features   # (n_drugs, feat_dim)
        self.ei    = graph.edge_index       # (2, n_edges)

        # Build sample list: (src, dst, label)
        samples = []
        seen    = set()

        # Positive samples from known interactions (undirected -> one per pair)
        for drug_a, drug_b, severity, _, _ in INTERACTIONS:
            if drug_a not in graph.drug_to_idx or drug_b not in graph.drug_to_idx:
                continue
            i, j = graph.drug_to_idx[drug_a], graph.drug_to_idx[drug_b]
            key  = (min(i, j), max(i, j))
            if key not in seen:
                seen.add(key)
                samples.append((i, j, severity))

        # Negative samples (pairs with no known interaction -> label=0)
        all_drugs = list(range(graph.n_drugs))
        max_pairs = (graph.n_drugs * (graph.n_drugs - 1)) // 2
        max_neg   = max_pairs - len(seen)
        num_neg   = min(augment_negatives, max_neg)

        logger.info(f"Adding {num_neg} negative samples (Max possible: {max_neg})")

        np.random.seed(42)
        neg_added = 0
        while neg_added < num_neg:
            i, j = np.random.choice(all_drugs, 2, replace=False)
            key  = (min(i, j), max(i, j))
            if key not in seen:
                seen.add(key)
                samples.append((i, j, 0))
                neg_added += 1

        # Train/val split
        np.random.shuffle(samples)
        n_train = int(len(samples) * 0.8)
        self.samples = samples[:n_train] if split == "train" else samples[n_train:]

        logger.info(f"Drug GNN {split}: {len(self.samples)} edge samples")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        src, dst, label = self.samples[idx]
        return (
            self.x,                                      # node features (shared)
            self.graph.edge_index,                       # graph structure (shared)
            torch.tensor(src,   dtype=torch.long),
            torch.tensor(dst,   dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def collate_fn(batch):
    """Custom collate: node features and edge_index are shared across samples."""
    x, ei, srcs, dsts, labels = zip(*batch)
    return (
        x[0],                               # same for all
        ei[0],                              # same for all
        torch.stack(srcs),
        torch.stack(dsts),
        torch.stack(labels),
    )


def train(args):
    print(f"\n{'-'*60}")
    print(f"  Drug Interaction GNN Training")
    print(f"  Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU:    {torch.cuda.get_device_name(0)}")
    print(f"{'-'*60}\n")

    graph    = DrugGraph()
    train_ds = DrugInteractionDataset(graph, args.negatives, "train")
    val_ds   = DrugInteractionDataset(graph, args.negatives, "val")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size * 2,
                              shuffle=False, collate_fn=collate_fn)

    model = DrugInteractionGNN(feat_dim=graph.feat_dim).to(DEVICE)
    n_p   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"GNN parameters: {n_p:,}")
    print(f"Drugs: {graph.n_drugs}  |  Known interactions: {len(INTERACTIONS)}\n")

    # Class weights (dangerous=2 interactions are rare but critical)
    weights = torch.tensor([1.0, 2.0, 4.0], device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
        pct_start=0.2,
    )

    x_global  = graph.node_features.to(DEVICE)
    ei_global = graph.edge_index.to(DEVICE)
    best_acc  = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_correct = t_total = t_loss = 0
        t0 = time.time()

        for x, ei, srcs, dsts, labels in train_loader:
            srcs, dsts, labels = srcs.to(DEVICE), dsts.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            logits = model(x_global, ei_global, srcs, dsts)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            t_loss    += loss.item() * srcs.size(0)
            t_correct += (logits.argmax(1) == labels).sum().item()
            t_total   += srcs.size(0)

        model.eval()
        v_correct = v_total = 0
        # Dangerous interaction recall (most important metric)
        d_tp = d_total = 0
        with torch.no_grad():
            for x, ei, srcs, dsts, labels in val_loader:
                srcs, dsts, labels = srcs.to(DEVICE), dsts.to(DEVICE), labels.to(DEVICE)
                logits = model(x_global, ei_global, srcs, dsts)
                preds  = logits.argmax(1)
                v_correct += (preds == labels).sum().item()
                v_total   += srcs.size(0)
                # Recall on dangerous (class 2)
                d_mask = labels == 2
                if d_mask.any():
                    d_tp    += (preds[d_mask] == 2).sum().item()
                    d_total += d_mask.sum().item()

        t_acc = t_correct / t_total * 100
        v_acc = v_correct / v_total * 100
        d_rec = d_tp / d_total * 100 if d_total > 0 else 0
        elapsed = time.time() - t0

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train {t_acc:.1f}% | Val {v_acc:.1f}% | "
              f"Danger-Recall {d_rec:.1f}% | "
              f"{elapsed:.0f}s")

        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), args.output)
            print(f"  -> [OK] Saved ({v_acc:.1f}%, danger-recall={d_rec:.1f}%)")

    print(f"\nBest val accuracy: {best_acc:.1f}%")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo",        action="store_true")
    p.add_argument("--drugbank_xml",default=None)
    p.add_argument("--epochs",      type=int,   default=60)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--negatives",   type=int,   default=300)
    p.add_argument("--output",      default="drug_gnn.pt")
    args = p.parse_args()
    train(args)
