"""Dataset and scaffold-based split for hERG data."""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from torch.utils.data import Dataset

from .featurizer import featurize

RDLogger.DisableLog("rdApp.*")


class HERGDataset(Dataset):
    """Map-style dataset over a SMILES/label CSV.

    Supports SMILES enumeration augmentation at ``__getitem__`` time so each
    epoch sees a randomized SMILES string for the same molecule.
    """

    def __init__(self, csv_path: str, augment: bool = False, seed: int = 0):
        self.csv_path = csv_path
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        df = pd.read_csv(csv_path)
        # Validate SMILES and drop invalid
        valid_mask = df["smiles"].apply(lambda s: Chem.MolFromSmiles(s) is not None)
        self.df = df.loc[valid_mask].reset_index(drop=True)
        self.smiles = self.df["smiles"].tolist()
        self.labels = self.df["type"].astype(np.float32).values
        # Cache canonical mols for fast augmentation
        self._mols = [Chem.MolFromSmiles(s) for s in self.smiles]

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> Optional[dict]:
        mol = self._mols[idx]
        if self.augment:
            try:
                smiles = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
            except Exception:
                smiles = self.smiles[idx]
        else:
            smiles = self.smiles[idx]
        feats = featurize(smiles)
        if feats is None:
            feats = featurize(self.smiles[idx])
        if feats is None:
            return None
        feats["label"] = float(self.labels[idx])
        feats["smiles"] = self.smiles[idx]
        return feats

    def get_smiles(self) -> List[str]:
        return self.smiles
