import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv, SAGEConv, GraphNorm, JumpingKnowledge
from torch_geometric.utils import dropout_edge, add_self_loops

class GCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden: int,
        num_layers: int,
        out_channels: int = 2,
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


class GAT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden: int,
        num_layers: int,
        out_channels: int = 2,
        heads: int = 4,                 # multi-head attention
        feat_dropout: float = 0.5,      # feature (MLP) dropout
        attn_dropout: float = 0.2,      # attention dropout inside GAT
        edge_drop: float = 0.2,
    ):
        super().__init__()

        assert hidden % heads == 0, "hidden must be divisible by heads when concat=True"
        self.edge_drop = edge_drop
        self.dropout = nn.Dropout(feat_dropout)

        # Input projection to constant hidden dim
        self.input_lin = nn.Linear(in_channels, hidden)

        # GAT convs: keep output width == hidden across layers
        per_head_dim = hidden // heads
        self.convs = nn.ModuleList([
            GATv2Conv(
                in_channels=hidden,
                out_channels=per_head_dim,
                heads=heads,
                concat=True,
                dropout=attn_dropout,
                add_self_loops=True,
                share_weights=False
            )
            for _ in range(num_layers)
        ])

        # Norms
        self.norms = nn.ModuleList([GraphNorm(hidden) for _ in range(num_layers)])

        # Jumping Knowledge
        self.jk = JumpingKnowledge(mode="cat", channels=hidden, num_layers=num_layers)
        jk_out = hidden * num_layers

        # Output head
        self.head = nn.Sequential(
            nn.Linear(jk_out, hidden),
            nn.GELU(),
            nn.Dropout(feat_dropout),
            nn.Linear(hidden, out_channels),
        )

        # Learnable residual scaling
        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, edge_index):
        # Structural dropout during training (keeps graph sparse)
        if self.training and self.edge_drop > 0:
            edge_index, _ = dropout_edge(edge_index, p=self.edge_drop, training=True)

        # Input projection
        h = self.input_lin(x)

        xs = []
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


class SAGE(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden: int,
        num_layers: int,
        out_channels: int = 2,
        dropout: float = 0.5,
        edge_drop: float = 0.2,
        aggr: str = "max",
    ):
        super().__init__()
        self.edge_drop = edge_drop
        self.dropout = nn.Dropout(dropout)

        # Input projection to constant hidden dim
        self.input_lin = nn.Linear(in_channels, hidden)

        # Convs: keep width == hidden across layers
        # tip: for "gcn" aggr you can set normalize=True, but mean/pool are usually best
        self.convs = nn.ModuleList([
            SAGEConv(
                in_channels=hidden,
                out_channels=hidden,
                aggr=aggr,
                project=True,
            )
            for _ in range(num_layers)
        ])

        # Norms
        self.norms = nn.ModuleList([GraphNorm(hidden) for _ in range(num_layers)])

        # Jumping Knowledge
        self.jk = JumpingKnowledge(mode="cat", channels=hidden, num_layers=num_layers)
        jk_out = hidden * num_layers

        # Output head
        self.head = nn.Sequential(
            nn.Linear(jk_out, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_channels),
        )

        # Learnable residual scaling
        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, edge_index):
        # GraphSAGE doesn’t need self-loops; keep your structural edge dropout
        if self.training and self.edge_drop > 0:
            edge_index, _ = dropout_edge(edge_index, p=self.edge_drop, training=True)

        h = self.input_lin(x)

        xs = []
        for conv, norm in zip(self.convs, self.norms):
            h_in = h
            h = conv(h, edge_index)
            h = norm(h)
            h = F.gelu(h)        # ReLU is classic; GELU often a touch better
            h = self.dropout(h)
            h = h_in + self.res_scale * h
            xs.append(h)

        h_jk = self.jk(xs)
        return self.head(h_jk)