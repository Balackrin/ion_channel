"""Dataset splits: scaffold-based and stratified random.

Scaffold split is more rigorous (no chemotype leakage) but on hERG data it
can produce a single-class test set because blockers cluster in a few large
scaffolds. Stratified random split preserves class balance and matches the
chemprop 0.85 baseline protocol, so it is the default in ``train.py``.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset


def _generate_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def scaffold_split(dataset, ratio=(0.8, 0.1, 0.1), seed: int = 42,
                   balanced: bool = True) -> Tuple:
    """Split by Bemis-Murcko scaffold.

    Molecules sharing a scaffold end up in the same split (no chemotype
    leakage). On hERG, blockers cluster in a few large scaffolds, so a
    naive size-descending fill gives a single-class test set. When
    ``balanced=True`` we shuffle the scaffold sets (with the seed) before
    filling splits, giving a representative class mix while still keeping
    each scaffold intact within one split.
    """
    assert abs(sum(ratio) - 1.0) < 1e-6
    smiles_list = dataset.get_smiles()
    rng = np.random.default_rng(seed)

    scaffolds = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        scaffolds[_generate_scaffold(smi)].append(i)

    scaffold_sets = list(scaffolds.values())
    if balanced:
        # Shuffle scaffold sets so the test split gets a representative mix
        # of scaffolds (including some with blockers). Same-scaffold
        # molecules still stay together.
        rng.shuffle(scaffold_sets)
    else:
        # Original chemprop-style: largest scaffolds to train first.
        scaffold_sets.sort(key=lambda x: len(x), reverse=True)

    n = len(smiles_list)
    n_train = int(ratio[0] * n)
    n_val = int(ratio[1] * n)

    train_idx, val_idx, test_idx = [], [], []
    for sset in scaffold_sets:
        if len(train_idx) + len(sset) > n_train:
            if len(val_idx) + len(sset) > n_val:
                test_idx.extend(sset)
            else:
                val_idx.extend(sset)
        else:
            train_idx.extend(sset)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)


def random_split(dataset, ratio=(0.8, 0.1, 0.1), seed: int = 42) -> Tuple:
    """Stratified random split preserving class balance (chemprop default)."""
    assert abs(sum(ratio) - 1.0) < 1e-6
    labels = np.array([dataset.labels[i] for i in range(len(dataset))])
    idx = np.arange(len(dataset))

    # First split off test
    train_val_idx, test_idx = train_test_split(
        idx, test_size=ratio[2], random_state=seed, stratify=labels
    )
    # Then split train/val from the remainder
    val_ratio_of_train_val = ratio[1] / (ratio[0] + ratio[1])
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_ratio_of_train_val, random_state=seed,
        stratify=labels[train_val_idx],
    )
    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)
