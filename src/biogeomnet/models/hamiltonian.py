"""Hamiltonian-inspired continuous-depth graph network.

Node features are treated as the position coordinate q of a separable system,
    H(q, p) = 1/2 ||p||^2 + V(q),
and evolved in network depth with leapfrog updates. A weight-tied,
distance-dependent message block supplies the learned force field. The scalar
readout is invariant to rigid motions of the input coordinates.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter, softmax


class RBFExpansion(nn.Module):
    def __init__(self, num_rbf: int, cutoff: float):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, cutoff, num_rbf))
        self.gamma = (num_rbf / cutoff) ** 2

    def forward(self, d):
        return torch.exp(-self.gamma * (d.unsqueeze(-1) - self.centers) ** 2)


class CosineCutoff(nn.Module):
    def __init__(self, cutoff: float):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, d):
        return 0.5 * (torch.cos(torch.pi * d / self.cutoff) + 1.0) * (d < self.cutoff).float()


class ForceBlock(nn.Module):
    """Distance-dependent message block for the learned force field."""

    def __init__(self, hidden: int, edge_dim: int):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.upd = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )

    def forward(self, q, edge_index, edge_feat):
        src, dst = edge_index
        m = self.msg(torch.cat([q[src], q[dst], edge_feat], dim=-1))
        agg = scatter(m, dst, dim=0, dim_size=q.size(0), reduce="sum")
        return self.upd(torch.cat([q, agg], dim=-1))


class HamiltonianNet(nn.Module):
    def __init__(
        self,
        node_dim: int,
        global_dim: int,
        hidden: int = 128,
        ode_steps: int = 6,
        n_edge_types: int = 3,
        num_rbf: int = 20,
        cutoff: float = 8.0,
        dropout: float = 0.1,
        use_geom_node: bool = True,
        use_geom_global: bool = True,
        atomic_dim: int = 25,
        **_unused,
    ):
        super().__init__()
        self.use_geom_node = use_geom_node
        self.use_geom_global = use_geom_global
        self.atomic_dim = atomic_dim
        self.ode_steps = ode_steps

        self.embed = nn.Linear(node_dim, hidden)
        self.rbf = RBFExpansion(num_rbf, cutoff)
        self.cutoff_fn = CosineCutoff(cutoff)
        self.edge_type_emb = nn.Embedding(n_edge_types, hidden // 4)
        edge_dim = num_rbf + hidden // 4 + 1
        self.force = ForceBlock(hidden, edge_dim)
        self.norm = nn.LayerNorm(hidden)

        self.att_gate = nn.Linear(hidden, 1)
        self.pool_norm = nn.LayerNorm(2 * hidden)
        self.global_mlp = nn.Sequential(
            nn.Linear(global_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1),
        )

    def forward(self, data):
        x = data.x
        if not self.use_geom_node:
            x = x.clone()
            x[:, self.atomic_dim:] = 0.0
        q = self.embed(x)
        p = torch.zeros_like(q)

        src, dst = data.edge_index
        dist = (data.pos[src] - data.pos[dst]).norm(dim=-1)
        edge_feat = torch.cat(
            [self.rbf(dist) * self.cutoff_fn(dist).unsqueeze(-1),
             self.edge_type_emb(data.edge_type),
             data.edge_weight.unsqueeze(-1)], dim=-1,
        )

        dt = 1.0 / self.ode_steps
        for _ in range(self.ode_steps):
            f = self.force(q, data.edge_index, edge_feat)
            p = p + 0.5 * dt * f
            q = q + dt * p
            f = self.force(q, data.edge_index, edge_feat)
            p = p + 0.5 * dt * f
        q = self.norm(q)

        h_mean = global_mean_pool(q, data.batch)
        alpha = softmax(self.att_gate(q), data.batch)
        h_att = scatter(alpha * q, data.batch, dim=0, reduce="sum")
        graph = self.pool_norm(torch.cat([h_mean, h_att], dim=-1))

        u = data.u if self.use_geom_global else torch.zeros_like(data.u)
        graph = torch.cat([graph, self.global_mlp(u)], dim=-1)
        return self.head(graph).squeeze(-1)
