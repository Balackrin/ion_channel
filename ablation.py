"""Ablation study for IC-PDDV-GNN.

Takes the best HPO configuration as the baseline (all ion-channel-specific
components ON) and flips each architecture switch OFF one at a time,
measuring the AUC drop. This quantifies the contribution of each
ion-channel-specific design choice:
  - PAGAT          : pharmacophore-aware attention (pore-binding prior)
  - PharmPool      : pharmacophore-gated readout
  - Residual+Norm  : deep D-MPNN stability
  - DescMLP        : physchem descriptor branch (pKa/LogP/charge)
  - MaskTask       : pharmacophore-mask self-supervised auxiliary head

Each variant trains a single model (no ensemble) for ``--epochs`` epochs and
reports val_auc / test_auc / test_prc / test_mcc.

Usage:
    python ablation.py --hpo_params best_hpo_params.json --epochs 50
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from pddv_gnn import HERGDataset, PDDVGNN, collate_fn, focal_loss, scaffold_split
from pddv_gnn.featurizer import N_DESCRIPTORS

import torch.nn.functional as F


def _collate(items):
    items = [it for it in items if it is not None]
    if not items:
        return None
    return collate_fn(items)


def _descriptor_stats(loader):
    desc = []
    for batch in loader:
        desc.append(batch["descriptors"].numpy())
    desc = np.concatenate([d.reshape(-1, N_DESCRIPTORS) for d in desc if d.size], axis=0)
    return desc.mean(axis=0), desc.std(axis=0) + 1e-6


def _normalize(batch, mean, std, device):
    batch["descriptors"] = ((batch["descriptors"] - mean) / std).to(device)
    batch["graph"] = batch["graph"].to(device)
    batch["pharm_mask"] = batch["pharm_mask"].to(device)
    batch["label"] = batch["label"].to(device)
    return batch


@torch.no_grad()
def _evaluate(model, loader, mean, std, device):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        if batch is None:
            continue
        batch = _normalize(batch, mean, std, device)
        out = model(batch)
        probs.extend(torch.sigmoid(out["herg_logits"]).cpu().numpy())
        labels.extend(batch["label"].cpu().numpy())
    probs = np.array(probs)
    labels = np.array(labels)
    if len(set(labels)) < 2:
        return 0.0, 0.0, 0.0
    auc = roc_auc_score(labels, probs)
    prc = average_precision_score(labels, probs)
    mcc = matthews_corrcoef(labels, (probs > 0.5).astype(int))
    return auc, prc, mcc


def train_variant(name: str, base_params: dict, overrides: dict,
                  train_ds, val_ds, test_ds, epochs: int, device) -> Dict:
    """Train one ablation variant and return metrics."""
    p = dict(base_params)
    p.update(overrides)
    hidden_dim = p["hidden_dim"]
    dmpnn_depth = p["dmpnn_depth"]
    gat_heads = p["gat_heads"]
    gat_layers = p["gat_layers"]
    lr = p["lr"]
    weight_decay = p["weight_decay"]
    dropout = p["dropout"]
    focal_gamma = p["focal_gamma"]
    mask_weight = p["mask_weight"]
    batch_size = p["batch_size"]
    warmup_ratio = p.get("warmup_ratio", 0.05)
    use_pagat = p.get("use_pagat", True)
    use_pharm_pool = p.get("use_pharm_pool", True)
    use_residual = p.get("use_residual", True)
    use_desc = p.get("use_desc", True)
    use_mask_task = p.get("use_mask_task", True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=_collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, collate_fn=_collate)

    stat_loader = DataLoader(train_ds, batch_size=256, shuffle=False, collate_fn=_collate)
    desc_mean, desc_std = _descriptor_stats(stat_loader)
    desc_mean_t = torch.from_numpy(desc_mean).float()
    desc_std_t = torch.from_numpy(desc_std).float()

    model = PDDVGNN(
        hidden_dim=hidden_dim, dmpnn_depth=dmpnn_depth,
        gat_heads=gat_heads, gat_layers=gat_layers,
        fusion_dropout=dropout, use_mask_task=use_mask_task,
        use_pagat=use_pagat, use_pharm_pool=use_pharm_pool,
        use_residual=use_residual, use_desc=use_desc,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = len(train_loader) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=lr, total_steps=steps, pct_start=warmup_ratio,
        anneal_strategy="cos")

    best_val_auc = 0.0
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            if batch is None:
                continue
            batch = _normalize(batch, desc_mean_t, desc_std_t, device)
            out = model(batch)
            loss = focal_loss(out["herg_logits"], batch["label"], gamma=focal_gamma)
            if use_mask_task and "mask_logits" in out:
                mask_logits = out["mask_logits"]
                mask_target = batch["pharm_mask"]
                m = min(mask_logits.size(0), mask_target.size(0))
                loss = loss + mask_weight * F.binary_cross_entropy_with_logits(
                    mask_logits[:m], mask_target[:m])
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
        val_auc, _, _ = _evaluate(model, val_loader, desc_mean_t, desc_std_t, device)
        best_val_auc = max(best_val_auc, val_auc)

    test_auc, test_prc, test_mcc = _evaluate(model, test_loader, desc_mean_t,
                                             desc_std_t, device)
    dt = time.time() - t0
    print(f"  [{name}] params={n_params:,} val_auc={best_val_auc:.4f} "
          f"test_auc={test_auc:.4f} test_prc={test_prc:.4f} "
          f"test_mcc={test_mcc:.4f} ({dt:.0f}s)")
    return {
        "name": name, "params": n_params,
        "val_auc": best_val_auc, "test_auc": test_auc,
        "test_prc": test_prc, "test_mcc": test_mcc,
        "overrides": overrides, "time_s": dt,
    }


def main():
    parser = argparse.ArgumentParser(description="Ablation study for IC-PDDV-GNN")
    parser.add_argument("--data", default="herg-5.csv")
    parser.add_argument("--hpo_params", default="best_hpo_params.json")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="scaffold", choices=["random", "scaffold"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="ablation_results.json")
    args = parser.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"Device: {device}")

    with open(args.hpo_params) as f:
        hpo = json.load(f)
    base_params = hpo["params"]
    print(f"Baseline params (best val_auc={hpo.get('best_val_auc','?')}):")
    for k, v in base_params.items():
        print(f"  {k}: {v}")

    full_ds = HERGDataset(args.data, augment=True, seed=args.seed)
    if args.split == "scaffold":
        train_ds, val_ds, test_ds = scaffold_split(full_ds, ratio=(0.8, 0.1, 0.1),
                                                   seed=args.seed, balanced=True)
    else:
        from pddv_gnn.split import random_split
        train_ds, val_ds, test_ds = random_split(full_ds, ratio=(0.8, 0.1, 0.1),
                                                 seed=args.seed)
    print(f"  {args.split} split: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    # ablation variants: baseline + flip each switch off
    variants = [
        ("Full (baseline)", {}),
        ("w/o PAGAT", {"use_pagat": False}),
        ("w/o PharmPool", {"use_pharm_pool": False}),
        ("w/o Residual", {"use_residual": False}),
        ("w/o DescMLP", {"use_desc": False}),
        ("w/o MaskTask", {"use_mask_task": False}),
    ]

    results: List[Dict] = []
    print(f"\nRunning {len(variants)} ablation variants, {args.epochs} epochs each\n")
    for name, overrides in variants:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        r = train_variant(name, base_params, overrides, train_ds, val_ds,
                          test_ds, args.epochs, device)
        results.append(r)

    # summary table
    print("\n" + "=" * 78)
    print("ABLATION SUMMARY")
    print("=" * 78)
    print(f"{'Variant':<18} {'params':<10} {'val_auc':<9} {'test_auc':<10} "
          f"{'test_prc':<10} {'test_mcc':<10} {'Δauc':<8}")
    base_auc = results[0]["test_auc"]
    for r in results:
        delta = r["test_auc"] - base_auc
        print(f"{r['name']:<18} {r['params']:<10,} {r['val_auc']:<9.4f} "
              f"{r['test_auc']:<10.4f} {r['test_prc']:<10.4f} {r['test_mcc']:<10.4f} "
              f"{delta:+.4f}")
    print("=" * 78)

    with open(args.output, "w") as f:
        json.dump({"baseline_val_auc": hpo.get("best_val_auc"),
                   "epochs": args.epochs, "results": results}, f, indent=2)
    print(f"\nSaved ablation results to {args.output}")


if __name__ == "__main__":
    main()
