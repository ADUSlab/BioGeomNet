"""PaiNN-style directional message passing (Schütt et al., 2021).

Each node has a scalar channel and an equivariant vector channel. Directional
messages use unit edge vectors; the regression head reads only scalar features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter, softmax


class CosineCutoff(nn.Module):
    def __init__(self, cutoff: float):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, d):
        fc = 0.5 * (torch.cos(torch.pi * d / self.cutoff) + 1.0)
        return fc * (d < self.cutoff).float()


class RBFExpansion(nn.Module):
    def __init__(self, num_rbf: int, cutoff: float):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, cutoff, num_rbf))
        self.gamma = (num_rbf / cutoff) ** 2

    def forward(self, d):
        return torch.exp(-self.gamma * (d.unsqueeze(-1) - self.centers) ** 2)


class PaiNNMessage(nn.Module):
    def __init__(self, hidden: int, num_rbf: int, n_edge_types: int):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden)
        )
        self.filter = nn.Linear(num_rbf + hidden // 4, 3 * hidden)
        self.type_emb = nn.Embedding(n_edge_types, hidden // 4)
        self.hidden = hidden

    def forward(self, s, v, edge_index, r_unit, rbf, fc, edge_type):
        src, dst = edge_index
        filt = self.filter(torch.cat([rbf, self.type_emb(edge_type)], dim=-1)) * fc
        x = self.phi(s[src]) * filt                      # (E, 3F)
        ds, dvs, dvv = torch.split(x, self.hidden, dim=-1)

        dv = dvs.unsqueeze(1) * v[src] + dvv.unsqueeze(1) * r_unit.unsqueeze(-1)  # (E,3,F)
        s_msg = scatter(ds, dst, dim=0, dim_size=s.size(0), reduce="sum")
        v_msg = scatter(dv, dst, dim=0, dim_size=s.size(0), reduce="sum")
        return s + s_msg, v + v_msg


class PaiNNUpdate(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.U = nn.Linear(hidden, hidden, bias=False)
        self.V = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden)
        )
        self.hidden = hidden

    def forward(self, s, v):
        Uv = self.U(v)                                   # (N,3,F)
        Vv = self.V(v)
        Vv_norm = torch.linalg.norm(Vv, dim=1)           # (N,F)
        a = self.mlp(torch.cat([s, Vv_norm], dim=-1))    # (N,3F)
        ass, asv, avv = torch.split(a, self.hidden, dim=-1)
        dot = (Uv * Vv).sum(dim=1)                        # (N,F)
        s = s + ass + asv * dot
        v = v + avv.unsqueeze(1) * Uv
        return s, v


class PaiNNNet(nn.Module):
    def __init__(
        self,
        node_dim: int,
        global_dim: int,
        hidden: int = 128,
        n_layers: int = 4,
        n_edge_types: int = 3,
        num_rbf: int = 20,
        cutoff: float = 8.0,
        dropout: float = 0.1,
        use_geom_node: bool = True,
        use_geom_global: bool = True,
        atomic_dim: int = 25,
        energy_head: bool = False,
        **_unused,
    ):
        super().__init__()
        self.use_geom_node = use_geom_node
        self.use_geom_global = use_geom_global
        self.atomic_dim = atomic_dim
        self.hidden = hidden
        self.num_rbf = num_rbf

        self.embed = nn.Linear(node_dim, hidden)
        self.rbf = RBFExpansion(num_rbf, cutoff)
        self.cutoff_fn = CosineCutoff(cutoff)
        self.messages = nn.ModuleList(
            [PaiNNMessage(hidden, num_rbf, n_edge_types) for _ in range(n_layers)]
        )
        self.updates = nn.ModuleList([PaiNNUpdate(hidden) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])

        self.att_gate = nn.Linear(hidden, 1)
        self.pool_norm = nn.LayerNorm(2 * hidden)
        self.global_mlp = nn.Sequential(
            nn.Linear(global_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1),
        )

        self.energy_head = energy_head
        if energy_head:
            self.energy_mlp = nn.Sequential(
                nn.Linear(2 * hidden + num_rbf, hidden), nn.SiLU(),
                nn.Linear(hidden, 1),
            )
            self.energy_scale = nn.Parameter(torch.tensor(1.0))
            self.energy_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, data, return_energy: bool = False):
        x = data.x
        if not self.use_geom_node:
            x = x.clone()
            x[:, self.atomic_dim:] = 0.0
        s = self.embed(x)
        v = torch.zeros(s.size(0), 3, self.hidden, device=s.device, dtype=s.dtype)

        src, dst = data.edge_index
        r = data.pos[src] - data.pos[dst]
        d = r.norm(dim=-1)
        r_unit = r / d.clamp(min=1e-8).unsqueeze(-1)
        rbf = self.rbf(d)
        fc = self.cutoff_fn(d).unsqueeze(-1)

        for msg, upd, norm in zip(self.messages, self.updates, self.norms):
            s, v = msg(s, v, data.edge_index, r_unit, rbf, fc, data.edge_type)
            s, v = upd(s, v)
            s = norm(s)

        h_mean = global_mean_pool(s, data.batch)
        alpha = softmax(self.att_gate(s), data.batch)
        h_att = scatter(alpha * s, data.batch, dim=0, reduce="sum")
        graph = self.pool_norm(torch.cat([h_mean, h_att], dim=-1))

        u = data.u if self.use_geom_global else torch.zeros_like(data.u)
        graph = torch.cat([graph, self.global_mlp(u)], dim=-1)
        y_main = self.head(graph).squeeze(-1)

        if not (return_energy and self.energy_head):
            return y_main

        mask = data.edge_type == 1
        e_src, e_dst = src[mask], dst[mask]
        feat = torch.cat([s[e_src], s[e_dst], rbf[mask]], dim=-1)
        eps = self.energy_mlp(feat).squeeze(-1) * fc[mask].squeeze(-1)
        n_graphs = int(data.batch.max()) + 1
        e_sum = scatter(eps, data.batch[e_src], dim=0, dim_size=n_graphs, reduce="sum")
        y_energy = 0.5 * self.energy_scale * e_sum + self.energy_bias
        return y_main, y_energy, eps
