"""IC-PDDV-GNN: Ion-Channel Pharmacophore-Decoupled Dual-View GNN.

Architecture (ion-channel specific):
  Branch A - DMPNN  : directed message passing over local chemical environment
                      (residual + LayerNorm for deep, stable training)
  Branch B - PAGAT  : Pharmacophore-Aware Graph Attention. Injects the hERG
                      binding-pharmacophore prior (basic amine / aromatic /
                      H-bond / halogen / charge) into the attention score so
                      the model learns pharmacophore-pharmacophore interactions
                      that drive pore binding (e.g. basic-amine<->aromatic
                      pi-stack, the hallmark of hERG blockers).
  Branch C - DescMLP: ion-channel physchem descriptors (pKa, charge, LogP, ...)
  Fusion   - gated cross-branch fusion
  Heads    - hERG blocker classifier + pharmacophore-mask aux head

All novelty switches are exposed for ablation:
  use_pagat / use_pharm_pool / use_residual / use_desc / use_mask_task
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, MessagePassing
from torch_geometric.utils import softmax

from .featurizer import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    N_DESCRIPTORS,
    N_PHARMACOPHORES,
    PHARM_TYPE_DIM,
)


# ---------------------------------------------------------------------------
# Branch A: residual + LayerNorm D-MPNN
# ---------------------------------------------------------------------------
class DMPNN(MessagePassing):
    """Directed message-passing NN with residual connections + LayerNorm.

    Messages live on directed edges; node update aggregates incoming edge
    messages. Residual + LayerNorm stabilize deep message passing so the
    model can exploit deeper receptive fields without gradient degradation.
    """

    def __init__(self, hidden_dim: int, depth: int, dropout: float = 0.1,
                 use_residual: bool = True):
        super().__init__(aggr="add")
        self.depth = depth
        self.hidden_dim = hidden_dim
        self.use_residual = use_residual
        self.W_i = nn.Linear(ATOM_FEAT_DIM + BOND_FEAT_DIM, hidden_dim)
        self.W_h = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(ATOM_FEAT_DIM + hidden_dim, hidden_dim)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(depth)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        # initial edge message from source node + bond features
        src = x[edge_index[0]]
        h0 = F.relu(self.W_i(torch.cat([src, edge_attr], dim=-1)))
        h = h0
        for l in range(self.depth - 1):
            m = self.propagate(edge_index, x=h, size=None)
            h_new = F.relu(h0 + self.W_h(m))          # inner residual (ChemProp style)
            h_new = self.norms[l](h_new)
            if self.use_residual:
                h = h + self.dropout(h_new)            # cross-layer residual
            else:
                h = self.dropout(h_new)
        # aggregate edge messages to nodes
        node_msg = torch.zeros(x.size(0), self.hidden_dim, device=x.device)
        node_msg.index_add_(0, edge_index[0], h)
        out = F.relu(self.W_o(torch.cat([x, node_msg], dim=-1)))
        return out

    def message(self, x_j):
        return x_j


# ---------------------------------------------------------------------------
# Branch B: Pharmacophore-Aware Graph Attention (PAGAT)  [core innovation]
# ---------------------------------------------------------------------------
class PAGATConv(MessagePassing):
    """Pharmacophore-Aware Graph Attention Convolution.

    Standard GAT attention is augmented with a pharmacophore-interaction bias:
    the attention logit between atoms i,j depends not only on their features
    but also on the pairing of their hERG-binding pharmacophore types. This
    lets the model explicitly learn, e.g., that a basic-amine atom attending
    to an aromatic-ring atom is informative for hERG pore binding (the
    ionic-lock + pi-stack motif).

    attention_logit(i,j) = a^T [ W h_i || W h_j ] + b^T [ p_i || p_j ]
    where p_* is the per-atom pharmacophore type vector.

    When ``use_pharm=False`` the pharmacophore bias is dropped and the layer
    degenerates to a standard multi-head GATConv (for ablation).
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4,
                 pharm_dim: int = PHARM_TYPE_DIM, dropout: float = 0.1,
                 concat: bool = True, neg_slope: float = 0.2,
                 use_pharm: bool = True):
        super().__init__(aggr="add", node_dim=0)
        self.heads = heads
        self.out_dim = out_dim // heads
        self.concat = concat
        self.use_pharm = use_pharm
        self.W = nn.Linear(in_dim, heads * self.out_dim, bias=False)
        self.att = nn.Parameter(torch.zeros(1, heads, 2 * self.out_dim))
        nn.init.xavier_uniform_(self.att)
        if use_pharm:
            self.att_pharm = nn.Linear(2 * pharm_dim, heads, bias=False)
        self.leaky = nn.LeakyReLU(neg_slope)
        self.dropout = nn.Dropout(dropout)
        # cached for interpretability (last forward's attention)
        self._alpha = None
        self._edge_index = None

    def forward(self, x, edge_index, pharm_type, return_attention_weights: bool = False):
        N = x.size(0)
        H, D = self.heads, self.out_dim
        x_h = self.W(x).view(N, H, D)
        out = self.propagate(edge_index, x=x_h, pharm=pharm_type, size=(N, N))
        out = out.view(N, H * D) if self.concat else out.mean(dim=1)
        if return_attention_weights:
            return out, (self._edge_index, self._alpha)
        return out

    def message(self, x_i, x_j, pharm_i, pharm_j, index, size_i):
        # x_i, x_j: [E, H, D]  (target, source)
        cat = torch.cat([x_i, x_j], dim=-1)                 # [E, H, 2D]
        logit = (cat * self.att).sum(dim=-1)                 # [E, H]
        if self.use_pharm:
            pharm_cat = torch.cat([pharm_i, pharm_j], dim=-1)  # [E, 2*pharm_dim]
            logit = logit + self.att_pharm(pharm_cat)          # [E, H]
        logit = self.leaky(logit)
        alpha = softmax(logit, index, num_nodes=size_i)      # [E, H] per-target
        alpha = self.dropout(alpha)
        self._alpha = alpha.detach()                         # cache for inspection
        self._edge_index = index.detach()
        return alpha.unsqueeze(-1) * x_j                     # [E, H, D]

    def update(self, aggr_out):
        return aggr_out


class PAGATBranch(nn.Module):
    """Stack of PAGAT layers producing per-node then graph-level embeddings."""

    def __init__(self, in_dim: int, hidden_dim: int, heads: int = 4,
                 layers: int = 2, dropout: float = 0.1, use_pharm: bool = True):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for l in range(layers):
            self.convs.append(PAGATConv(hidden_dim, hidden_dim, heads=heads,
                                        dropout=dropout, use_pharm=use_pharm))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.use_pharm = use_pharm

    def forward(self, x, edge_index, pharm_type, batch):
        h = self.input_proj(x)
        for conv, norm in zip(self.convs, self.norms):
            h = F.elu(conv(h, edge_index, pharm_type))
            h = norm(h)
        return h  # per-node embeddings


# ---------------------------------------------------------------------------
# Pharmacophore-aware attention pooling (graph-level readout)
# ---------------------------------------------------------------------------
class PharmAwarePooling(nn.Module):
    """Attention pooling gated by per-atom pharmacophore type.

    The attention score of each atom is a function of BOTH its learned
    embedding and its hERG pharmacophore type, so the readout can up-weight
    pore-relevant pharmacophores (basic amine, aromatic) when forming the
    graph representation. When ``use_pharm=False`` it degenerates to vanilla
    attention pooling (for ablation).
    """

    def __init__(self, hidden_dim: int, pharm_dim: int = PHARM_TYPE_DIM,
                 use_pharm: bool = True):
        super().__init__()
        self.use_pharm = use_pharm
        in_dim = hidden_dim + (pharm_dim if use_pharm else 0)
        self.score = nn.Linear(in_dim, 1)

    def forward(self, node_emb, pharm_type, batch, num_graphs: int):
        if self.use_pharm:
            cat = torch.cat([node_emb, pharm_type], dim=-1)
        else:
            cat = node_emb
        s = self.score(cat).squeeze(-1)                  # [N]
        w = softmax(s, batch, num_nodes=num_graphs)      # per-molecule softmax
        pooled = torch.zeros(num_graphs, node_emb.size(-1),
                             device=node_emb.device, dtype=node_emb.dtype)
        pooled.index_add_(0, batch, w.unsqueeze(-1) * node_emb)
        return pooled


# ---------------------------------------------------------------------------
# Branch C: descriptor MLP
# ---------------------------------------------------------------------------
class DescriptorMLP(nn.Module):
    """MLP over ion-channel-relevant descriptors (LogP, TPSA, pKa, charge...)."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Cross-branch gated fusion
# ---------------------------------------------------------------------------
class GateFusion(nn.Module):
    """Gated fusion of graph + descriptor branch embeddings.

    Learns a soft gate over branches so the model can rely on the graph
    view for substructure reasoning and the descriptor view for physchem
    priors (pKa, lipophilicity) that govern pore residence.
    """

    def __init__(self, hidden_dim: int, n_branches: int, dropout: float = 0.3):
        super().__init__()
        self.n_branches = n_branches
        self.gate = nn.Linear(n_branches * hidden_dim, n_branches * hidden_dim)
        self.proj = nn.Linear(n_branches * hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, *embs):
        concat = torch.cat(list(embs), dim=-1)
        gate = torch.sigmoid(self.gate(concat))
        fused = self.proj(gate * concat)
        return self.dropout(fused)


class PDDVGNN(nn.Module):
    """Full IC-PDDV-GNN model for hERG ion-channel blockade prediction.

    Three parallel branches (D-MPNN, PAGAT, descriptor MLP) fused with a
    gated mechanism. The fused embedding feeds the hERG classification head
    and a per-atom pharmacophore-mask auxiliary head (self-supervised
    regularizer pushing the model to recognize hERG-relevant substructures).

    Ablation switches:
      use_pagat      : if False, PAGAT -> vanilla GAT (no pharm in attention)
      use_pharm_pool : if False, readout ignores pharmacophore type
      use_residual   : if False, D-MPNN drops residual connections
      use_desc       : if False, descriptor branch is disabled
      use_mask_task  : if False, no auxiliary pharmacophore-mask head
    """

    def __init__(self, hidden_dim: int = 256, dmpnn_depth: int = 4,
                 gat_heads: int = 4, gat_layers: int = 2,
                 fusion_dropout: float = 0.3, desc_dropout: float = 0.2,
                 use_mask_task: bool = True, use_pagat: bool = True,
                 use_pharm_pool: bool = True, use_residual: bool = True,
                 use_desc: bool = True):
        super().__init__()
        self.use_mask_task = use_mask_task
        self.use_desc = use_desc
        self.use_pharm_pool = use_pharm_pool

        # Branch A: D-MPNN over atom + bond features
        self.dmpnn = DMPNN(hidden_dim, dmpnn_depth, dropout=0.1,
                           use_residual=use_residual)

        # Branch B: PAGAT over atom features + pharmacophore prior
        self.pagat = PAGATBranch(
            ATOM_FEAT_DIM, hidden_dim, heads=gat_heads, layers=gat_layers,
            dropout=0.1, use_pharm=use_pagat,
        )
        self.pool_dmpnn = PharmAwarePooling(hidden_dim, use_pharm=use_pharm_pool)
        self.pool_pagat = PharmAwarePooling(hidden_dim, use_pharm=use_pharm_pool)

        # Branch C: descriptor MLP
        if use_desc:
            self.desc_mlp = DescriptorMLP(N_DESCRIPTORS, hidden_dim,
                                          dropout=desc_dropout)
            n_branches = 3
        else:
            n_branches = 2

        # Cross-branch gated fusion
        self.fusion = GateFusion(hidden_dim, n_branches, fusion_dropout)

        # Heads
        self.herg_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        if use_mask_task:
            # per-atom pharmacophore prediction from D-MPNN node embeddings
            self.mask_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, N_PHARMACOPHORES),
            )

    def encode(self, batch) -> tuple:
        graph = batch["graph"]
        x = graph.x
        edge_index = graph.edge_index
        edge_attr = graph.edge_attr
        b = graph.batch
        pharm_type = getattr(graph, "pharm_type", None)
        num_graphs = b.max().item() + 1 if b is not None else 1

        # Branch A: D-MPNN -> mean-pool graph embedding
        node_emb_a = self.dmpnn(x, edge_index, edge_attr)
        g_dmpnn = self.pool_dmpnn(node_emb_a, pharm_type, b, num_graphs)

        # Branch B: PAGAT -> attention-pool graph embedding
        node_emb_b = self.pagat(x, edge_index, pharm_type, b)
        g_pagat = self.pool_pagat(node_emb_b, pharm_type, b, num_graphs)

        # fusion inputs
        embs = [g_dmpnn, g_pagat]
        if self.use_desc:
            g_desc = self.desc_mlp(batch["descriptors"])
            embs.append(g_desc)
        else:
            g_desc = None

        fused = self.fusion(*embs)
        # node embeddings for mask head: combine both branches
        node_emb = node_emb_a + node_emb_b
        return fused, node_emb

    def forward(self, batch) -> dict:
        fused, node_emb = self.encode(batch)
        out = {
            "herg_logits": self.herg_head(fused).squeeze(-1),
            "embedding": fused,
        }
        if self.use_mask_task:
            out["mask_logits"] = self.mask_head(node_emb)
        return out
