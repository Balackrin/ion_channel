"""PDDV-GNN model: D-MPNN global branch + GAT branch + descriptor MLP,
gated fusion, hERG head + pharmacophore mask auxiliary head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, MessagePassing

from .featurizer import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    N_DESCRIPTORS,
    N_PHARMACOPHORES,
)


class DMPNN(MessagePassing):
    """Directed message-passing neural network (ChemProp-style).

    Messages live on directed edges; node update aggregates incoming edge
    messages. Avoids the self-loop issue of vanilla MPNN.
    """

    def __init__(self, hidden_dim: int, depth: int, dropout: float = 0.1):
        super().__init__(aggr="add")
        self.depth = depth
        self.hidden_dim = hidden_dim
        self.W_i = nn.Linear(ATOM_FEAT_DIM + BOND_FEAT_DIM, hidden_dim)
        self.W_h = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(ATOM_FEAT_DIM + hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        # Initial edge message from source node + bond features
        src = x[edge_index[0]]
        h0 = F.relu(self.W_i(torch.cat([src, edge_attr], dim=-1)))
        h = h0
        for _ in range(self.depth - 1):
            # Aggregate messages at destination node, then update edge messages
            m = self.propagate(edge_index, x=h, size=None)
            # message to edge = aggregated messages of incoming edges (excluding self)
            h = F.relu(h0 + self.W_h(m))
            h = self.dropout(h)
        # Aggregate edge messages to nodes
        node_msg = torch.zeros(x.size(0), self.hidden_dim, device=x.device)
        node_msg.index_add_(0, edge_index[0], h)
        out = F.relu(self.W_o(torch.cat([x, node_msg], dim=-1)))
        return out

    def message(self, x_j):
        return x_j


class GATBranch(nn.Module):
    """Graph attention branch producing a global graph embedding."""

    def __init__(self, in_dim: int, hidden_dim: int, heads: int = 4,
                 layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.convs.append(GATConv(in_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        self.norms.append(nn.LayerNorm(hidden_dim))
        for _ in range(layers - 1):
            self.convs.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, x, edge_index, batch):
        for conv, norm in zip(self.convs, self.norms):
            x = F.elu(conv(x, edge_index))
            x = norm(x)
        return global_mean_pool(x, batch)


class DescriptorMLP(nn.Module):
    """MLP over handcrafted descriptors (LogP, TPSA, basic-amines, pKa, ...)."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class GateFusion(nn.Module):
    """Gated fusion of the three branch embeddings."""

    def __init__(self, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.gate = nn.Linear(3 * hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(3 * hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, g_global, g_gat, g_desc):
        concat = torch.cat([g_global, g_gat, g_desc], dim=-1)
        gate = torch.sigmoid(self.gate(concat))
        fused = self.proj(gate * concat)
        return self.dropout(fused)


class PDDVGNN(nn.Module):
    """Full PDDV-GNN model.

    Three parallel branches (D-MPNN, GAT, descriptor MLP) are fused with a
    gated mechanism. The fused embedding feeds the hERG classification head
    and a per-atom pharmacophore-mask auxiliary head (self-supervised
    regularizer that pushes the model to recognize hERG-relevant substructures).
    """

    def __init__(self, hidden_dim: int = 256, dmpnn_depth: int = 4,
                 gat_heads: int = 4, gat_layers: int = 2,
                 fusion_dropout: float = 0.3, desc_dropout: float = 0.2,
                 use_mask_task: bool = True):
        super().__init__()
        self.use_mask_task = use_mask_task

        # Branch A: D-MPNN over atom + bond features
        self.dmpnn = DMPNN(hidden_dim, dmpnn_depth, dropout=0.1)

        # Branch B: GAT over the same node embeddings (parallel view)
        self.gat = GATBranch(ATOM_FEAT_DIM, hidden_dim, gat_heads, gat_layers, dropout=0.1)

        # Branch C: descriptor MLP (descriptor input is normalized externally)
        self.desc_mlp = DescriptorMLP(N_DESCRIPTORS, hidden_dim, dropout=desc_dropout)

        # Gated fusion
        self.fusion = GateFusion(hidden_dim, fusion_dropout)

        # Heads
        self.herg_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        if use_mask_task:
            # Per-atom pharmacophore prediction from D-MPNN node embeddings
            self.mask_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, N_PHARMACOPHORES),
            )

    def encode(self, batch) -> torch.Tensor:
        graph = batch["graph"]
        x, edge_index, edge_attr, b = graph.x, graph.edge_index, graph.edge_attr, graph.batch

        # Branch A: D-MPNN
        node_emb = self.dmpnn(x, edge_index, edge_attr)
        g_global = global_mean_pool(node_emb, b)

        # Branch B: GAT (operates on raw atom features, parallel view)
        g_gat = self.gat(x, edge_index, b)

        # Branch C: descriptor MLP
        g_desc = self.desc_mlp(batch["descriptors"])

        return self.fusion(g_global, g_gat, g_desc), node_emb

    def forward(self, batch) -> dict:
        fused, node_emb = self.encode(batch)
        out = {
            "herg_logits": self.herg_head(fused).squeeze(-1),
            "embedding": fused,
        }
        if self.use_mask_task:
            out["mask_logits"] = self.mask_head(node_emb)
        return out
