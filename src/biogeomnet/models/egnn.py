"""E(3)-invariant message passing for binding-affinity regression.

Messages depend on interatomic distances expanded in Gaussian radial basis
functions and on learned edge-type embeddings. Coordinates remain fixed. The
pooled node representation is concatenated with graph-level descriptors before
regression.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter, softmax


class RBFExpansion(nn.Module):
    """Expand a scalar distance into Gaussian radial basis functions."""

    def __init__(self, num_rbf: int = 16, cutoff: float = 8.0):
        super().__init__()
        centers = torch.linspace(0.0, cutoff, num_rbf)
        self.register_buffer("centers", centers)
        self.gamma = (num_rbf / cutoff) ** 2

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist.unsqueeze(-1) - self.centers
        return torch.exp(-self.gamma * diff**2)


class EGNNLayer(nn.Module):
    """Invariant message passing over typed edges."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float = 0.1, attention: bool = False):
        super().__init__()
        self.attention = attention
        self.msg = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        if attention:
            self.att = nn.Sequential(
                nn.Linear(hidden + edge_dim, hidden // 2), nn.SiLU(),
                nn.Linear(hidden // 2, 1),
            )
        self.upd = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_feat):
        src, dst = edge_index
        m = self.msg(torch.cat([h[src], h[dst], edge_feat], dim=-1))
        if self.attention:
            logit = self.att(torch.cat([m, edge_feat], dim=-1))
            alpha = softmax(logit, dst, num_nodes=h.size(0))  # over incoming edges
            agg = scatter(alpha * m, dst, dim=0, dim_size=h.size(0), reduce="sum")
        else:
            agg = scatter(m, dst, dim=0, dim_size=h.size(0), reduce="sum")
        out = self.upd(torch.cat([h, agg], dim=-1))
        return self.norm(h + self.dropout(out))


class BioGeomNet(nn.Module):
    def __init__(
        self,
        node_dim: int,
        global_dim: int,
        hidden: int = 128,
        n_layers: int = 4,
        n_edge_types: int = 3,
        num_rbf: int = 16,
        cutoff: float = 8.0,
        dropout: float = 0.1,
        attention: bool = False,
        use_geom_node: bool = True,
        use_geom_global: bool = True,
        atomic_dim: int = 25,
        **_unused,
    ):
        super().__init__()
        self.use_geom_node = use_geom_node
        self.use_geom_global = use_geom_global
        self.atomic_dim = atomic_dim

        self.embed = nn.Linear(node_dim, hidden)
        self.rbf = RBFExpansion(num_rbf, cutoff)
        self.edge_type_emb = nn.Embedding(n_edge_types, hidden // 4)
        edge_dim = num_rbf + hidden // 4 + 1

        self.layers = nn.ModuleList(
            [EGNNLayer(hidden, edge_dim, dropout, attention=attention) for _ in range(n_layers)]
        )

        self.att_gate = nn.Linear(hidden, 1)
        self.pool_norm = nn.LayerNorm(2 * hidden)

        self.global_mlp = nn.Sequential(
            nn.Linear(global_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, data):
        x = data.x
        if not self.use_geom_node:
            x = x.clone()
            x[:, self.atomic_dim:] = 0.0
        h = self.embed(x)
        src, dst = data.edge_index
        dist = (data.pos[src] - data.pos[dst]).norm(dim=-1)
        edge_feat = torch.cat(
            [
                self.rbf(dist),
                self.edge_type_emb(data.edge_type),
                data.edge_weight.unsqueeze(-1),
            ],
            dim=-1,
        )

        for layer in self.layers:
            h = layer(h, data.edge_index, edge_feat)

        h_mean = global_mean_pool(h, data.batch)
        alpha = softmax(self.att_gate(h), data.batch)
        h_att = scatter(alpha * h, data.batch, dim=0, reduce="sum")
        graph = self.pool_norm(torch.cat([h_mean, h_att], dim=-1))

        u = data.u if self.use_geom_global else torch.zeros_like(data.u)
        u = self.global_mlp(u)
        graph = torch.cat([graph, u], dim=-1)
        return self.head(graph).squeeze(-1)
