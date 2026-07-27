"""Interpretability: identify molecular substructures contributing to hERG
activity predictions.

Two complementary methods:

1. **Fragment ablation** — BRICS-decompose the molecule, then mask each
   fragment's atoms (zero their features) and measure the change in
   predicted hERG probability. Large ΔP indicates a fragment the model
   relies on. This is the most actionable view for medicinal chemists
   because it directly answers "which substructure should I modify?".

2. **GAT attention** — extract the per-atom attention weights from the
   GAT branch to produce an atom-level heatmap of model focus.

Both methods return rankings + human-readable SMARTS/SMILES for the top
contributing fragments, suitable for direct reporting.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import BRICS

from .featurizer import featurize, collate_fn


def _brics_fragments_with_atoms(mol) -> List[Tuple[str, List[int]]]:
    """BRICS-decompose and map each fragment back to its atom indices in mol.

    Returns a list of (fragment_smi, [atom_indices_in_parent]). BRICS
    fragments carry [*] attachment markers; we strip them and match the
    resulting core against the parent via substructure search.
    """
    frag_smiles = list(BRICS.BRICSDecompose(mol))
    dummy = Chem.MolFromSmarts("[#0]")
    result = []
    used_atoms: set = set()
    for fsmi in frag_smiles:
        frag = Chem.MolFromSmiles(fsmi)
        if frag is None:
            continue
        # Strip dummy attachment atoms to get the core substructure
        core = Chem.DeleteSubstructs(frag, dummy)
        if core is None or core.GetNumAtoms() == 0:
            continue
        matches = mol.GetSubstructMatches(core)
        if not matches:
            continue
        # Pick the match with the most unused atoms (greedy, non-overlapping)
        best = None
        best_new = 0
        for m in matches:
            new_atoms = set(m) - used_atoms
            if len(new_atoms) > best_new:
                best_new = len(new_atoms)
                best = m
        if best is None or best_new == 0:
            continue
        used_atoms.update(best)
        result.append((fsmi, list(best)))
    return result


@torch.no_grad()
def _predict_proba(model, smiles: str, desc_mean, desc_std, device) -> float:
    """Single-SMILES hERG probability (no MC dropout)."""
    feats = featurize(smiles)
    if feats is None:
        return float("nan")
    batch = collate_fn([feats])
    batch["descriptors"] = ((batch["descriptors"] - desc_mean) / desc_std).to(device)
    batch["graph"] = batch["graph"].to(device)
    batch["pharm_mask"] = batch["pharm_mask"].to(device)
    out = model(batch)
    return float(torch.sigmoid(out["herg_logits"]).item())


def _mask_atoms_in_graph(graph_data, atom_indices: List[int]):
    """Zero the features of the given atom indices (in-place on a clone)."""
    import copy
    g = copy.deepcopy(graph_data)
    if atom_indices:
        idx = torch.tensor(atom_indices, dtype=torch.long)
        g.x[idx] = 0.0
    return g


def fragment_ablation(model, smiles: str, desc_mean, desc_std, device,
                      top_k: int = 5) -> Dict:
    """Identify the molecular fragments most contributing to hERG prediction.

    For each BRICS fragment, mask its atoms and measure ΔP = P(original) −
    P(masked). A positive ΔP means removing that fragment *decreases* the
    predicted blocker probability → the fragment *drives* the blocker
    prediction (active/toxicophore). A negative ΔP means the fragment
    *suppresses* the blocker prediction (protective).

    Returns the original probability, full fragment ranking, and a
    human-readable summary.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"error": "invalid SMILES"}

    p_original = _predict_proba(model, smiles, desc_mean, desc_std, device)
    if np.isnan(p_original):
        return {"error": "featurization failed"}

    frag_atoms = _brics_fragments_with_atoms(mol)
    if not frag_atoms:
        return {
            "smiles": smiles,
            "probability": p_original,
            "prediction": int(p_original > 0.5),
            "fragments": [],
            "note": "BRICS produced no fragments (molecule too small or cyclic).",
        }

    contributions = []
    for frag_smi, atom_idx in frag_atoms:
        # Build a masked version: zero out the fragment's atom features
        feats = featurize(smiles)
        if feats is None:
            continue
        feats["graph"] = _mask_atoms_in_graph(feats["graph"], atom_idx)
        batch = collate_fn([feats])
        batch["descriptors"] = ((batch["descriptors"] - desc_mean) / desc_std).to(device)
        batch["graph"] = batch["graph"].to(device)
        batch["pharm_mask"] = batch["pharm_mask"].to(device)
        with torch.no_grad():
            p_masked = float(torch.sigmoid(model(batch)["herg_logits"]).item())
        delta = p_original - p_masked  # >0 means fragment drove blocker prediction
        contributions.append({
            "fragment_smiles": frag_smi,
            "atom_indices": atom_idx,
            "delta_prob": delta,
            "masked_prob": p_masked,
            "role": "toxicophore" if delta > 0.05 else
                    "protective" if delta < -0.05 else "neutral",
        })

    # Rank by absolute contribution
    contributions.sort(key=lambda x: abs(x["delta_prob"]), reverse=True)

    return {
        "smiles": smiles,
        "probability": p_original,
        "prediction": int(p_original > 0.5),
        "n_fragments": len(contributions),
        "top_fragments": contributions[:top_k],
        "all_fragments": contributions,
    }


@torch.no_grad()
def atom_attention_weights(model, smiles: str, desc_mean, desc_std, device) -> Optional[np.ndarray]:
    """Extract per-atom attention weights from the GAT branch.

    Returns an array of shape (n_atoms,) with normalized attention scores
    (higher = more attention from the model). Returns None if the model
    has no GAT branch or extraction fails.
    """
    feats = featurize(smiles)
    if feats is None:
        return None
    batch = collate_fn([feats])
    batch["descriptors"] = ((batch["descriptors"] - desc_mean) / desc_std).to(device)
    batch["graph"] = batch["graph"].to(device)
    batch["pharm_mask"] = batch["pharm_mask"].to(device)

    graph = batch["graph"]
    x, edge_index = graph.x, graph.edge_index

    # Run GAT branch's first layer to get attention weights
    gat = getattr(model, "gat", None)
    if gat is None or not gat.convs:
        return None
    conv = gat.convs[0]
    try:
        out = conv(x, edge_index, return_attention_weights=True)
        # PyG GATConv returns (x, (edge_index, alpha)) when return_attention_weights=True
        if isinstance(out, tuple):
            _, (attn_edge_index, alpha) = out[1] if len(out) == 2 else (out[0], out[1])
            # Sum attention received per destination node
            n_atoms = x.size(0)
            atom_attn = np.zeros(n_atoms)
            for k, dst in enumerate(attn_edge_index[1].cpu().numpy()):
                atom_attn[dst] += float(alpha[k])
            # Normalize to [0,1]
            if atom_attn.max() > 0:
                atom_attn = atom_attn / atom_attn.max()
            return atom_attn
    except Exception:
        return None
    return None


def explain(model, smiles: str, desc_mean, desc_std, device,
            top_k: int = 5) -> Dict:
    """Full explanation: fragment ablation + atom attention.

    Output is JSON-serializable for direct API exposure.
    """
    result = fragment_ablation(model, smiles, desc_mean, desc_std, device, top_k)

    attn = atom_attention_weights(model, smiles, desc_mean, desc_std, device)
    if attn is not None:
        result["atom_attention"] = attn.tolist()
        # Map top attentive atoms to elements
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            top_atom_idx = np.argsort(attn)[::-1][:5].tolist()
            result["top_attentive_atoms"] = [
                {"index": int(i),
                 "atom": mol.GetAtomWithIdx(i).GetSymbol(),
                 "attention": float(attn[i])}
                for i in top_atom_idx
            ]

    # Human-readable summary
    if "top_fragments" in result and result["top_fragments"]:
        topx = result["top_fragments"][0]
        result["summary"] = (
            f"Predicted hERG blocker probability: {result['probability']:.3f} "
            f"({'blocker' if result['prediction'] == 1 else 'non-blocker'}). "
            f"Most influential fragment: {topx['fragment_smiles']} "
            f"(ΔP={topx['delta_prob']:+.3f}, role={topx['role']})."
        )
    return result


def explain_batch(model, smiles_list: List[str], desc_mean, desc_std, device,
                  top_k: int = 3) -> List[Dict]:
    """Run explain() over a batch of SMILES."""
    return [explain(model, s, desc_mean, desc_std, device, top_k) for s in smiles_list]
