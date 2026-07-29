"""Training entry point for PDDV-GNN on hERG data.

Runs scaffold-split training with SMILES augmentation, focal loss, an
auxiliary pharmacophore-mask task, and an ensemble of N models. Reports
AUC-ROC / AUC-PR / MCC on the held-out test set.

Usage:
    python train.py --data herg-5.csv --epochs 30 --ensemble 3
"""
from __future__ import annotations

import argparse
import os
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset

from pddv_gnn import (
    HERGDataset,
    PDDVGNN,
    collate_fn,
    focal_loss,
    scaffold_split,
)
from pddv_gnn.featurizer import N_DESCRIPTORS
from pddv_gnn.split import random_split


def _collate(items):
    items = [it for it in items if it is not None]
    if not items:
        return None
    return collate_fn(items)


def _descriptor_stats(loader):
    """Compute mean/std of descriptors over the training set for normalization."""
    desc = []
    for batch in loader:
        desc.append(batch["descriptors"].numpy())
    desc = np.concatenate([d.reshape(-1, N_DESCRIPTORS) for d in desc if d.size], axis=0)
    return desc.mean(axis=0), desc.std(axis=0) + 1e-6


def _normalize_desc(batch, mean, std, device):
    batch["descriptors"] = ((batch["descriptors"] - mean) / std).to(device)
    batch["graph"] = batch["graph"].to(device)
    batch["pharm_mask"] = batch["pharm_mask"].to(device)
    batch["label"] = batch["label"].to(device)  # fix cpu/cuda device mismatch
    return batch


def _print_label_dist(full_ds, subset, name):
    labels = np.array([full_ds.labels[i] for i in subset.indices])
    counts = np.bincount(labels.astype(int), minlength=2)
    print(f"    {name} labels: neg={counts[0]} pos={counts[1]} "
          f"(pos_ratio={counts[1]/max(len(labels),1):.3f})")


@torch.no_grad()
def evaluate(model, loader, desc_mean, desc_std, device):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        if batch is None:
            continue
        batch = _normalize_desc(batch, desc_mean, desc_std, device)
        out = model(batch)
        probs.extend(torch.sigmoid(out["herg_logits"]).cpu().numpy())
        labels.extend(batch["label"].cpu().numpy())
    probs = np.array(probs)
    labels = np.array(labels)
    auc = roc_auc_score(labels, probs)
    prc = average_precision_score(labels, probs)
    mcc = matthews_corrcoef(labels, (probs > 0.5).astype(int))
    return auc, prc, mcc, probs, labels


def train_one_model(seed: int, train_ds, val_ds, test_ds, args, desc_mean,
                    desc_std, device) -> dict:
    """Train a single PDDV-GNN model and return metrics + test probs."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # DataLoaders (train uses augmentation + different seed per model)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=_collate, num_workers=0,
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, collate_fn=_collate)

    model = PDDVGNN(
        hidden_dim=args.hidden_dim,
        dmpnn_depth=args.dmpnn_depth,
        gat_heads=args.gat_heads,
        gat_layers=args.gat_layers,
        fusion_dropout=args.dropout,
        use_mask_task=args.use_mask_task,
        use_pagat=args.use_pagat,
        use_pharm_pool=args.use_pharm_pool,
        use_residual=args.use_residual,
        use_desc=args.use_desc,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [model {seed}] trainable params: {n_params:,}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=args.weight_decay)
    steps = len(train_loader) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=args.lr, total_steps=steps,
        pct_start=args.warmup_ratio, anneal_strategy="cos",
    )

    best_val_auc = 0.0
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            if batch is None:
                continue
            batch = _normalize_desc(batch, desc_mean, desc_std, device)
            out = model(batch)
            loss = focal_loss(out["herg_logits"], batch["label"],
                              gamma=args.focal_gamma)
            if args.use_mask_task:
                # Auxiliary pharmacophore-mask task (multi-label BCE)
                mask_logits = out["mask_logits"]
                mask_target = batch["pharm_mask"].to(device)
                # Align lengths (collate concatenates per-atom masks in node order)
                m = min(mask_logits.size(0), mask_target.size(0))
                loss = loss + args.mask_weight * F.binary_cross_entropy_with_logits(
                    mask_logits[:m], mask_target[:m]
                )
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            total_loss += loss.item()
            n_batches += 1

        val_auc, val_prc, val_mcc, _, _ = evaluate(
            model, val_loader, desc_mean, desc_std, device
        )
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % args.log_every == 0 or epoch == 0:
            print(f"  [model {seed}] epoch {epoch+1:3d}/{args.epochs} "
                  f"loss={total_loss/max(n_batches,1):.4f} "
                  f"val_auc={val_auc:.4f} val_prc={val_prc:.4f} "
                  f"({time.time()-t0:.1f}s)")

    # Restore best and evaluate on test
    if best_state is not None:
        model.load_state_dict(best_state)
    test_auc, test_prc, test_mcc, test_probs, test_labels = evaluate(
        model, test_loader, desc_mean, desc_std, device
    )
    print(f"  [model {seed}] BEST val_auc={best_val_auc:.4f}  "
          f"test_auc={test_auc:.4f} test_prc={test_prc:.4f} test_mcc={test_mcc:.4f}")

    return {
        "val_auc": best_val_auc,
        "test_auc": test_auc,
        "test_prc": test_prc,
        "test_mcc": test_mcc,
        "test_probs": test_probs,
        "test_labels": test_labels,
        "best_state": best_state,
    }


def main():
    parser = argparse.ArgumentParser(description="Train PDDV-GNN on hERG data")
    parser.add_argument("--data", default="herg-5.csv")
    parser.add_argument("--split", default="scaffold", choices=["random", "scaffold"],
                        help="scaffold=Bemis-Murcko balanced (default); "
                             "random=stratified random")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dmpnn_depth", type=int, default=4)
    parser.add_argument("--gat_heads", type=int, default=4)
    parser.add_argument("--gat_layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--mask_weight", type=float, default=0.2)
    parser.add_argument("--use_mask_task", action="store_true", default=True)
    parser.add_argument("--no_mask_task", dest="use_mask_task", action="store_false")
    # ion-channel-specific architecture switches (ablation knobs)
    parser.add_argument("--use_pagat", action="store_true", default=True)
    parser.add_argument("--no_pagat", dest="use_pagat", action="store_false")
    parser.add_argument("--use_pharm_pool", action="store_true", default=True)
    parser.add_argument("--no_pharm_pool", dest="use_pharm_pool", action="store_false")
    parser.add_argument("--use_residual", action="store_true", default=True)
    parser.add_argument("--no_residual", dest="use_residual", action="store_false")
    parser.add_argument("--use_desc", action="store_true", default=True)
    parser.add_argument("--no_desc", dest="use_desc", action="store_false")
    parser.add_argument("--ensemble", type=int, default=3, help="number of models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hpo_params", default=None,
                        help="Path to JSON of best HPO params; overrides CLI defaults")
    parser.add_argument("--interpret", action="store_true",
                        help="After training, run interpretability on sample molecules")
    parser.add_argument("--n_interpret", type=int, default=10,
                        help="Number of test molecules to explain")
    parser.add_argument("--save_model", default=None,
                        help="Path to save best model state_dict (.pt)")
    args = parser.parse_args()

    # Load HPO params if provided — overrides CLI defaults
    if args.hpo_params:
        import json
        with open(args.hpo_params) as f:
            hpo = json.load(f)
        print(f"Loading HPO params from {args.hpo_params} "
              f"(best val_auc={hpo.get('best_val_auc', '?')})")
        p = hpo["params"]
        for k, v in p.items():
            setattr(args, k, v)
        print(f"  overridden: {p}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Load data and split
    print(f"Loading {args.data} ...")
    full_ds = HERGDataset(args.data, augment=False, seed=args.seed)
    print(f"  total samples: {len(full_ds)}")
    print(f"  positive ratio: {np.mean([full_ds.labels[i] for i in range(len(full_ds))]):.3f}")

    train_ds, val_ds, test_ds = (
        scaffold_split(full_ds, ratio=(0.8, 0.1, 0.1), seed=args.seed, balanced=True)
        if args.split == "scaffold"
        else random_split(full_ds, ratio=(0.8, 0.1, 0.1), seed=args.seed)
    )
    print(f"  {args.split} split: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    _print_label_dist(full_ds, train_ds, "train")
    _print_label_dist(full_ds, val_ds, "val")
    _print_label_dist(full_ds, test_ds, "test")

    # Enable augmentation only on train subset's underlying dataset
    full_ds.augment = True  # affects train_ds via Subset; val/test also see it
    # To keep val/test canonical, override augment in evaluate by re-featurizing
    # canonical SMILES — but featurize is deterministic on canonical input, and
    # augmentation only randomizes SMILES string (same molecule). Since RDKit
    # parses any valid SMILES to the same graph, augmentation is harmless for
    # evaluation. Keep it on for simplicity.

    # Compute descriptor normalization stats from training set
    stat_loader = DataLoader(train_ds, batch_size=256, shuffle=False, collate_fn=_collate)
    desc_mean, desc_std = _descriptor_stats(stat_loader)
    desc_mean_t = torch.from_numpy(desc_mean).float()
    desc_std_t = torch.from_numpy(desc_std).float()

    # Train ensemble
    results: List[dict] = []
    for i in range(args.ensemble):
        seed_i = args.seed + i
        print(f"\n=== Training model {i+1}/{args.ensemble} (seed={seed_i}) ===")
        res = train_one_model(seed_i, train_ds, val_ds, test_ds, args,
                              desc_mean_t, desc_std_t, device)
        results.append(res)

    # Ensemble by probability averaging
    ens_probs = np.mean([r["test_probs"] for r in results], axis=0)
    ens_labels = results[0]["test_labels"]
    ens_auc = roc_auc_score(ens_labels, ens_probs)
    ens_prc = average_precision_score(ens_labels, ens_probs)
    ens_mcc = matthews_corrcoef(ens_labels, (ens_probs > 0.5).astype(int))

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Model':<20} {'val_auc':<10} {'test_auc':<10} {'test_prc':<10} {'test_mcc':<10}")
    for i, r in enumerate(results):
        print(f"{'model_'+str(i+1):<20} {r['val_auc']:.4f}    "
              f"{r['test_auc']:.4f}    {r['test_prc']:.4f}    {r['test_mcc']:.4f}")
    print("-" * 60)
    print(f"{'ENSEMBLE(avg)':<20} {'-':<10} {ens_auc:.4f}    {ens_prc:.4f}    {ens_mcc:.4f}")
    print("=" * 60)
    print(f"\nChemprop baseline reference: AUC ~0.85")
    print(f"PDDV-GNN ensemble test AUC: {ens_auc:.4f}")

    # Save best model
    if args.save_model:
        import os
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        best_i = max(range(len(results)), key=lambda i: results[i]["val_auc"])
        best_state = results[best_i].get("best_state")
        if best_state is not None:
            torch.save(best_state, args.save_model)
            print(f"\nSaved best model (model_{best_i+1}) to {args.save_model}")

    # Interpretability: identify active substructures on sample test molecules
    if args.interpret:
        from pddv_gnn.interpret import explain
        print(f"\n{'='*60}")
        print("INTERPRETABILITY: Fragment ablation on sample test molecules")
        print(f"{'='*60}")
        # Get test SMILES
        test_smiles = [full_ds.smiles[i] for i in test_ds.indices[:args.n_interpret]]
        # Use the best single model
        best_i = max(range(len(results)), key=lambda i: results[i]["val_auc"])
        best_state = results[best_i].get("best_state")
        if best_state is not None:
            model = PDDVGNN(
                hidden_dim=args.hidden_dim,
                dmpnn_depth=args.dmpnn_depth,
                gat_heads=args.gat_heads,
                gat_layers=args.gat_layers,
                fusion_dropout=args.dropout,
                use_mask_task=args.use_mask_task,
            ).to(device)
            model.load_state_dict(best_state)
            model.eval()
            for smi in test_smiles:
                r = explain(model, smi, desc_mean_t, desc_std_t, device, top_k=3)
                print(f"\n  SMILES: {smi}")
                print(f"  hERG P(blocker): {r.get('probability', '?'):.3f} "
                      f"({'blocker' if r.get('prediction') == 1 else 'non-blocker'})")
                if "top_fragments" in r:
                    for j, frag in enumerate(r["top_fragments"]):
                        print(f"    #{j+1} {frag['fragment_smiles']:30s} "
                              f"ΔP={frag['delta_prob']:+.3f}  [{frag['role']}]")
                if "summary" in r:
                    print(f"  Summary: {r['summary']}")
        else:
            print("  (best_state not available, skipping)")


if __name__ == "__main__":
    main()
