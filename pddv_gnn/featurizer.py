"""Molecular featurization for ion-channel (hERG) modeling.

Produces a PyG ``Data`` object carrying:
  - atom features (x)            : one-hot atomic / degree / charge / hybrid / aromatic ...
  - bond features (edge_attr)    : bond type / conjugated / in-ring / stereo
  - pharmacophore type per atom  : explicit hERG-binding-pharmacophore prior
  - descriptors                  : ion-channel-relevant physchem vector
  - pharmacophore mask           : per-atom multi-label mask (auxiliary task)

hERG binding-pharmacophore rationale (ion-channel specificity):
  - basic_amine   : protonatable N -> ionic lock with acidic pore residues
                    (hERG: Asp/Glu near selectivity filter)
  - aromatic_ring : pi-stacking with Tyr652 / Phe656 lining the pore
  - hbond_donor/acceptor : H-bond with Ser624 / Ser649 pore-lining residues
  - halogen / fluorine : modulates lipophilicity & metabolic stability,
                    tunes pore-cavity residence
  - positive_charge : cationic species -> strong electrostatic pore attraction
The per-atom pharmacophore type vector is fed into PAGAT so attention can
explicitly model pharmacophore-pharmacophore interactions (e.g. the
"basic-amine + aromatic" combination that is the hallmark of hERG blockers).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from torch_geometric.data import Data

# ---------------------------------------------------------------------------
# hERG / ion-channel binding pharmacophores (SMARTS)
# ---------------------------------------------------------------------------
PHARMACOPHORE_SMARTS = {
    "basic_amine": "[NX3;H2,H1;!$(NC=O);!$([n])]",   # protonatable amine -> ionic lock
    "aromatic_6": "a1aaaaa1",                          # pi-stacking w/ Tyr652/Phe656
    "aromatic_5": "a1aaaa1",                           # 5-member aromatic pi-stack
    "hbond_donor": "[N,O;!$([n]);!H0]",               # H-bond to Ser624/Ser649
    "hbond_acceptor": "[#7,#8;!$([n]);H0]",           # H-bond acceptor
    "fluorine": "[F]",                                 # lipophilicity / stability tuning
    "halogen_heavy": "[Cl,Br,I]",                      # heavy halogen pore interactions
    "positive_charge": "[+,+2,+3]",                    # cation -> electrostatic pore attraction
}

# Atom feature dim: 118 (atomic num) + 7 (degree) + 5 (charge) + 6 (hybrid)
# + 1 (aromatic) + 1 (chirality) + 1 (Hs) = 139
ATOM_FEAT_DIM = 139
# Bond feature dim: 4 (bond type one-hot) + 1 (conjugated) + 1 (in_ring) + 1 (stereo) = 7
BOND_FEAT_DIM = 7
# Per-atom pharmacophore type vector dim = number of pharmacophores
PHARM_TYPE_DIM = len(PHARMACOPHORE_SMARTS)
# Multi-label pharmacophore mask dim (same set, used as aux target)
N_PHARMACOPHORES = len(PHARMACOPHORE_SMARTS)

# Ion-channel-relevant descriptor set (hERG-specific physchem)
N_DESCRIPTORS = 25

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


def _safe_substruct_matches(mol, smarts: str):
    """Robust substructure match that returns [] on invalid SMARTS."""
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        return []
    return mol.GetSubstructMatches(patt)


def mol_to_graph(mol) -> Data:
    """Convert an RDKit Mol to a PyG Data with atom/bond features + pharm type."""
    n = mol.GetNumAtoms()

    # --- per-atom pharmacophore type vector (hERG binding prior) ---
    pharm_type = np.zeros((n, PHARM_TYPE_DIM), dtype=np.float32)
    for k, (name, smarts) in enumerate(PHARMACOPHORE_SMARTS.items()):
        for match in _safe_substruct_matches(mol, smarts):
            for idx in match:
                pharm_type[idx, k] = 1.0

    # --- atom features ---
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
    x = torch.tensor(np.array(atom_feats), dtype=torch.float)
    pharm_type_t = torch.tensor(pharm_type, dtype=torch.float)

    # --- bond features ---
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
        edge_index = [[0, 0]]
        edge_attr = [[0.0] * BOND_FEAT_DIM]

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(np.array(edge_attr), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, pharm_type=pharm_type_t)


def compute_descriptors(mol) -> np.ndarray:
    """Ion-channel-relevant descriptor vector (hERG pore-binding physchem).

    Groups:
      - bulk/lipophilicity: MolWt, LogP, TPSA, LabuteASA
      - H-bond capacity: HBA, HBD, rotatable bonds
      - ring topology: aromatic / aliphatic / saturated ring counts, FractionCSP3
      - ion-channel pharmacophore counts: basic amines, halogens, aromatic atoms
      - charge distribution: max/min/abs partial charges (protonation tendency)
      - composite hERG indices: amine+aromatic combo, lipophilic density, flexibility
    """
    n_amine = len(_safe_substruct_matches(mol, PHARMACOPHORE_SMARTS["basic_amine"]))
    n_arom6 = len(_safe_substruct_matches(mol, PHARMACOPHORE_SMARTS["aromatic_6"]))
    n_arom5 = len(_safe_substruct_matches(mol, PHARMACOPHORE_SMARTS["aromatic_5"]))
    n_halogen = (
        len(_safe_substruct_matches(mol, PHARMACOPHORE_SMARTS["fluorine"]))
        + len(_safe_substruct_matches(mol, PHARMACOPHORE_SMARTS["halogen_heavy"]))
    )

    # Compute Gasteiger partial charges so GetPartialCharge is meaningful
    # (needed for protonation / electrostatic pore-attraction descriptors)
    try:
        AllChem.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    n_rot = Descriptors.NumRotatableBonds(mol)
    n_arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    n_aliph_rings = rdMolDescriptors.CalcNumAliphaticRings(mol)
    n_sat_rings = rdMolDescriptors.CalcNumSaturatedRings(mol)
    n_hetero = rdMolDescriptors.CalcNumHeteroatoms(mol)
    n_rings = rdMolDescriptors.CalcNumRings(mol)

    # aromatic atom proportion (pi-stacking capacity with Tyr652/Phe656)
    n_arom_atoms = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    n_atoms = mol.GetNumAtoms()
    arom_prop = n_arom_atoms / max(n_atoms, 1)

    # partial charges (protonation / electrostatic attraction to pore)
    try:
        charges = [float(a.GetPartialCharge()) for a in mol.GetAtoms()]
        max_pc = max(charges) if charges else 0.0
        min_pc = min(charges) if charges else 0.0
        max_abs_pc = max(abs(c) for c in charges) if charges else 0.0
    except Exception:
        max_pc = min_pc = max_abs_pc = 0.0

    pka = _estimate_pka(mol, n_amine, logp)

    # composite hERG indices
    amine_arom_combo = n_amine * (n_arom6 + n_arom5)  # hallmark hERG blocker motif
    lipophilic_density = logp / max(mw, 1.0) * 100.0   # LogP per 100 Da
    flexibility = n_rot / max(n_atoms, 1)               # conformational adaptability to pore
    tpsa_density = tpsa / max(mw, 1.0) * 100.0
    balaban_j = Descriptors.BalabanJ(mol)

    feats = [
        mw,                                    # 1
        logp,                                  # 2
        tpsa,                                  # 3
        Descriptors.NumHAcceptors(mol),        # 4
        Descriptors.NumHDonors(mol),           # 5
        n_rot,                                 # 6  flexibility
        n_arom_rings,                          # 7
        n_aliph_rings,                         # 8
        n_sat_rings,                           # 9
        n_amine,                               # 10 basic amine -> ionic lock
        pka,                                   # 11 protonation tendency
        Descriptors.FractionCSP3(mol),         # 12
        n_hetero,                              # 13
        arom_prop,                             # 14 pi-stacking capacity
        max_pc,                                # 15 max partial charge
        min_pc,                                # 16 min partial charge
        max_abs_pc,                            # 17 charge polarity
        Descriptors.LabuteASA(mol),            # 18 solvent-accessible surface
        balaban_j,                             # 19 topological connectivity
        n_halogen,                             # 20 halogen count
        amine_arom_combo,                      # 21 hERG hallmark motif
        lipophilic_density,                    # 22
        flexibility,                           # 23
        tpsa_density,                          # 24
        n_rings,                               # 25
    ]
    arr = np.array(feats, dtype=np.float32)
    # guard against inf/nan
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _estimate_pka(mol, n_amine: int, logp: float) -> float:
    """Empirical pKa estimate for basic amines (hERG pore ionic lock strength).

    hERG blockers are often protonated at physiological pH; a higher basic-amine
    pKa strengthens the ionic interaction with acidic pore residues.
    """
    return 8.0 + 0.5 * n_amine - 0.1 * logp


def compute_pharm_mask(mol) -> np.ndarray:
    """Per-atom multi-label pharmacophore mask (auxiliary self-supervised target)."""
    n = mol.GetNumAtoms()
    mask = np.zeros((n, N_PHARMACOPHORES), dtype=np.float32)
    for k, (name, smarts) in enumerate(PHARMACOPHORE_SMARTS.items()):
        for match in _safe_substruct_matches(mol, smarts):
            for idx in match:
                mask[idx, k] = 1.0
    return mask


def featurize(smiles: str) -> Optional[dict]:
    """Featurize a SMILES string into graph + descriptors + pharm mask + pharm type."""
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
