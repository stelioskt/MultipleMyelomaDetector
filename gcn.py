import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GraphNorm, JumpingKnowledge
from torch_geometric.utils import dropout_edge, add_self_loops

class GCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden: int = 128,
        out_channels: int = 2,
        num_layers: int = 4,
        dropout: float = 0.5,
        edge_drop: float = 0.2,
    ):
        super().__init__()

        self.edge_drop = edge_drop
        self.dropout = nn.Dropout(dropout)

        # Input projection to constant hidden dim
        self.input_lin = nn.Linear(in_channels, hidden)

        # Convs + norms
        self.convs = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(num_layers)])
        self.norms = nn.ModuleList([GraphNorm(hidden) for _ in range(num_layers)])

        # Jumping Knowledge to aggregate multi-depth features
        self.jk = JumpingKnowledge(mode="cat", channels=hidden, num_layers=num_layers)      # "last" | "max" | "cat"
        jk_out = hidden * num_layers

        # Output head
        self.head = nn.Sequential(
            nn.Linear(jk_out, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_channels),
        )

        # Optional residual scaling parameter (helps stability)
        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, edge_index):
        # Self-loops at runtime
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        # Structural dropout during training
        if self.training and self.edge_drop > 0:
            edge_index, _ = dropout_edge(edge_index, p=self.edge_drop, training=True)

        # Input projection
        x = self.input_lin(x)

        xs = []
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h_in = h
            h = conv(h, edge_index)
            h = norm(h)
            h = F.gelu(h)
            h = self.dropout(h)
            # Residual connection with learnable scaling
            h = h_in + self.res_scale * h
            xs.append(h)

        h_jk = self.jk(xs)
        out = self.head(h_jk)
        return out