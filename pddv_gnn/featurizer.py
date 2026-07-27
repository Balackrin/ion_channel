"""Molecular featurization: 2D graph + descriptors + pharmacophore mask.

Produces a PyG ``Data`` object for the graph branch plus a descriptor vector
for the descriptor branch. Designed for hERG: includes basic-amine count and
pKa estimate as ion-channel-relevant descriptors.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from torch_geometric.data import Data

# hERG-relevant pharmacophore SMARTS (validated against RDKit parser)
PHARMACOPHORE_SMARTS = {
    "basic_amine": "[NX3;H2,H1;!$(NC=O);!$([n])]",
    "aromatic_ring": "a1aaaaa1",
    "fluorine": "[F]",
    "aromatic_5": "a1aaaa1",
}

# Atom feature dim: 118 (atomic num) + 7 (degree) + 5 (charge) + 6 (hybrid)
# + 1 (aromatic) + 1 (chirality) + 1 (Hs) = 139
ATOM_FEAT_DIM = 139
# Bond feature dim: 4 (bond type one-hot) + 1 (conjugated) + 1 (in_ring) + 1 (stereo) = 7
BOND_FEAT_DIM = 7
N_DESCRIPTORS = 11
N_PHARMACOPHORES = len(PHARMACOPHORE_SMARTS)

ATOM_LIST = list(range(1, 119))
HYBRID_LIST = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
    Chem.HybridizationType.UNSPECIFIED,
]


def _one_hot(val, choices):
    return [int(val == c) for c in choices]


def mol_to_graph(mol) -> Data:
    """Convert an RDKit Mol to a PyG Data with atom/bond features."""
    atom_feats = []
    for atom in mol.GetAtoms():
        atom_feats.append(
            _one_hot(atom.GetAtomicNum(), ATOM_LIST)  # 118
            + _one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6])  # 7
            + _one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])  # 5
            + _one_hot(atom.GetHybridization(), HYBRID_LIST)  # 6
            + [int(atom.GetIsAromatic())]  # 1
            + [int(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)]  # 1
            + [atom.GetTotalNumHs()]  # 1
        )
    # Note: this is the rich feature; dimension = 118+7+5+6+1+1+1 = 139
    x = torch.tensor(np.array(atom_feats), dtype=torch.float)

    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feats = (
            _one_hot(bond.GetBondTypeAsDouble(), [1.0, 1.5, 2.0, 3.0])
            + [int(bond.GetIsConjugated())]
            + [int(bond.IsInRing())]
            + [int(bond.GetStereo() != Chem.BondStereo.STEREONONE)]
        )
        edge_index += [[i, j], [j, i]]
        edge_attr += [feats, feats]

    if not edge_index:
        # single-atom molecule: add self loop to keep graph valid
        edge_index = [[0, 0]]
        edge_attr = [[0.0] * BOND_FEAT_DIM]

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(np.array(edge_attr), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def _safe_substruct_matches(mol, smarts: str):
    """Robust substructure match that returns [] on invalid SMARTS."""
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        return []
    return mol.GetSubstructMatches(patt)


def compute_descriptors(mol) -> np.ndarray:
    """hERG-relevant descriptors incl. basic-amine count and pKa estimate."""
    n_amine = len(_safe_substruct_matches(mol, PHARMACOPHORE_SMARTS["basic_amine"]))
    feats = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumRotatableBonds(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        rdMolDescriptors.CalcNumAliphaticRings(mol),
        n_amine,
        _estimate_pka(mol, n_amine),
        Descriptors.FractionCSP3(mol),
    ]
    return np.array(feats, dtype=np.float32)


def _estimate_pka(mol, n_amine: int) -> float:
    """Empirical pKa estimate based on basic-amine count and LogP."""
    logp = Descriptors.MolLogP(mol)
    return 8.0 + 0.5 * n_amine - 0.1 * logp


def compute_pharm_mask(mol) -> np.ndarray:
    """Per-atom multi-label pharmacophore mask (for auxiliary mask task)."""
    n = mol.GetNumAtoms()
    mask = np.zeros((n, N_PHARMACOPHORES), dtype=np.float32)
    for k, (name, smarts) in enumerate(PHARMACOPHORE_SMARTS.items()):
        for match in _safe_substruct_matches(mol, smarts):
            for idx in match:
                mask[idx, k] = 1.0
    return mask


def featurize(smiles: str) -> Optional[dict]:
    """Featurize a SMILES string into graph + descriptors + pharm mask."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "graph": mol_to_graph(mol),
        "descriptors": compute_descriptors(mol),
        "pharm_mask": compute_pharm_mask(mol),
        "n_atoms": mol.GetNumAtoms(),
    }


def collate_fn(items: List[dict]) -> dict:
    """Collate a list of featurized items into a batched dict.

    Uses PyG ``Batch`` for graphs so D-MPNN/GAT can use ``graph.batch``.
    Items without a ``label`` key (e.g. raw inference) get label -1.
    """
    from torch_geometric.data import Batch

    graphs = Batch.from_data_list([it["graph"] for it in items])
    descriptors = torch.from_numpy(np.stack([it["descriptors"] for it in items]))
    pharm_masks = torch.from_numpy(
        np.concatenate([it["pharm_mask"] for it in items], axis=0)
    )
    labels = torch.tensor(
        [it.get("label", -1.0) for it in items], dtype=torch.float
    )
    smiles = [it.get("smiles", "") for it in items]
    return {
        "graph": graphs,
        "descriptors": descriptors,
        "pharm_mask": pharm_masks,
        "label": labels,
        "smiles": smiles,
    }
