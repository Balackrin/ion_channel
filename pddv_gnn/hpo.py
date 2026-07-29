"""Optuna-based hyperparameter + architecture optimization for IC-PDDV-GNN.

Runs N trials of Bayesian (TPE) search over BOTH optimizer hyperparameters
(lr, weight decay, dropout, focal gamma, ...) AND architecture switches
(use_pagat, use_pharm_pool, use_residual, use_desc, use_mask_task). Each
trial trains for ``epochs_per_trial`` epochs and is scored by validation AUC.

The architecture switches are part of the search so HPO can discover which
ion-channel-specific components contribute most. The best trial's config is
then used as the baseline for the ablation study (ablation = take the best
config and flip each switch off, measuring the AUC drop).

Designed to run on GPU; each trial trains a single model.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict

import numpy as np
import optuna
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from pddv_gnn import HERGDataset, PDDVGNN, collate_fn, focal_loss, scaffold_split
from pddv_gnn.split import random_split
from pddv_gnn.featurizer import N_DESCRIPTORS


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
    """Move all batch tensors to device (fixes the cpu/cuda label mismatch bug)."""
    batch["descriptors"] = ((batch["descriptors"] - mean) / std).to(device)
    batch["graph"] = batch["graph"].to(device)
    batch["pharm_mask"] = batch["pharm_mask"].to(device)
    batch["label"] = batch["label"].to(device)  # critical: label must be on device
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
        return 0.0, 0.0
    return roc_auc_score(labels, probs), float(np.mean(labels == 1))


def _train_one_trial(trial: optuna.Trial, train_ds, val_ds, device, args) -> float:
    """Train one model with hyperparameters + architecture suggested by Optuna."""
    # --- optimizer / model hyperparameters ---
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 192, 256, 384, 512])
    dmpnn_depth = trial.suggest_int("dmpnn_depth", 3, 6)
    gat_heads = trial.suggest_categorical("gat_heads", [2, 4, 8])
    gat_layers = trial.suggest_int("gat_layers", 1, 3)
    lr = trial.suggest_float("lr", 5e-4, 3e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    focal_gamma = trial.suggest_float("focal_gamma", 1.0, 3.0)
    mask_weight = trial.suggest_float("mask_weight", 0.0, 0.4)
    batch_size = trial.suggest_categorical("batch_size", [256, 512])
    warmup_ratio = trial.suggest_float("warmup_ratio", 0.03, 0.15)

    # --- architecture switches (ion-channel-specific ablation knobs) ---
    use_pagat = trial.suggest_categorical("use_pagat", [True, False])
    use_pharm_pool = trial.suggest_categorical("use_pharm_pool", [True, False])
    use_residual = trial.suggest_categorical("use_residual", [True, False])
    use_desc = trial.suggest_categorical("use_desc", [True, False])
    use_mask_task = trial.suggest_categorical("use_mask_task", [True, False])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=_collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=_collate)

    # descriptor stats from this trial's train loader
    stat_loader = DataLoader(train_ds, batch_size=256, shuffle=False, collate_fn=_collate)
    desc_mean, desc_std = _descriptor_stats(stat_loader)
    desc_mean_t = torch.from_numpy(desc_mean).float()
    desc_std_t = torch.from_numpy(desc_std).float()

    model = PDDVGNN(
        hidden_dim=hidden_dim,
        dmpnn_depth=dmpnn_depth,
        gat_heads=gat_heads,
        gat_layers=gat_layers,
        fusion_dropout=dropout,
        use_mask_task=use_mask_task,
        use_pagat=use_pagat,
        use_pharm_pool=use_pharm_pool,
        use_residual=use_residual,
        use_desc=use_desc,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = len(train_loader) * args.epochs_per_trial
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=lr, total_steps=steps,
        pct_start=warmup_ratio, anneal_strategy="cos",
    )

    best_val_auc = 0.0
    for epoch in range(args.epochs_per_trial):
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
                loss = loss + mask_weight * torch.nn.functional.binary_cross_entropy_with_logits(
                    mask_logits[:m], mask_target[:m]
                )
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()

        val_auc, _ = _evaluate(model, val_loader, desc_mean_t, desc_std_t, device)
        best_val_auc = max(best_val_auc, val_auc)
        # report intermediate for pruning (skip warmup epochs)
        if epoch >= 3:
            trial.report(val_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return best_val_auc


def run_hpo(args) -> Dict:
    """Run Optuna HPO and return the best hyperparameters + architecture."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading {args.data} ...")

    full_ds = HERGDataset(args.data, augment=True, seed=args.seed)
    if args.split == "scaffold":
        train_ds, val_ds, _ = scaffold_split(full_ds, ratio=(0.8, 0.2, 0.0),
                                             seed=args.seed, balanced=True)
        print(f"  scaffold split: train={len(train_ds)} val={len(val_ds)}")
    else:
        train_ds, val_ds, _ = random_split(full_ds, ratio=(0.8, 0.2, 0.0),
                                           seed=args.seed)
        print(f"  random split: train={len(train_ds)} val={len(val_ds)}")

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=3)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    print(f"\nStarting HPO: {args.n_trials} trials, {args.epochs_per_trial} epochs/trial\n")

    def objective(trial):
        t0 = time.time()
        try:
            auc = _train_one_trial(trial, train_ds, val_ds, device, args)
            tag = " ".join(f"{k}={v}" for k, v in trial.params.items()
                           if k.startswith("use_"))
            print(f"  Trial {trial.number}: val_auc={auc:.4f}  "
                  f"({time.time()-t0:.0f}s)  [{tag}]")
            return auc
        except optuna.TrialPruned:
            print(f"  Trial {trial.number}: PRUNED ({time.time()-t0:.0f}s)")
            raise
        except Exception as e:
            print(f"  Trial {trial.number}: FAILED ({e})")
            return 0.0

    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)

    best = study.best_trial
    print("\n" + "=" * 60)
    print("HPO COMPLETE")
    print("=" * 60)
    print(f"Best trial: #{best.number}")
    print(f"Best val_auc: {best.value:.4f}")
    print("Best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")
    print("=" * 60)

    with open(args.output, "w") as f:
        json.dump({"best_val_auc": best.value, "params": best.params,
                   "n_trials": args.n_trials,
                   "epochs_per_trial": args.epochs_per_trial}, f, indent=2)
    print(f"\nSaved best params to {args.output}")

    return best.params


def main():
    parser = argparse.ArgumentParser(description="Optuna HPO for IC-PDDV-GNN")
    parser.add_argument("--data", default="herg-5.csv")
    parser.add_argument("--split", default="scaffold", choices=["random", "scaffold"])
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument("--epochs_per_trial", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="best_hpo_params.json")
    args = parser.parse_args()
    run_hpo(args)


if __name__ == "__main__":
    main()
