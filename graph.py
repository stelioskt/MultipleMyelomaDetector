import torch
from torch_geometric.data import Data
from torch_geometric.utils import coalesce
from collections import defaultdict
import numpy as np

def build_graph(supervoxels, features, labels, components, centroids, pid):
    feats = torch.tensor(features, dtype=torch.float)
    y = torch.tensor(np.array(labels, dtype=np.int64), dtype=torch.long)
    comp = torch.tensor(components, dtype=torch.long)
    pos = torch.tensor(centroids, dtype=torch.float)

    sv = np.asarray(supervoxels, dtype=np.int64)
    if sv.size == 0:
        return Data(
            x=feats, edge_index=torch.empty((2,0), dtype=torch.long), y=y,
            sv_ids=torch.empty((0,), dtype=torch.long), pid=pid
        )

    # ---- Validate compact IDs and alignment ----
    unique_ids = np.unique(sv)
    unique_ids = unique_ids[unique_ids > 0]
    if unique_ids.size:
        expected = np.arange(1, unique_ids.max() + 1, dtype=np.int64)
        assert unique_ids.size == expected.size and np.all(unique_ids == expected), \
            "Supervoxel IDs must be compact 1..N (0 is background)."
        N = int(unique_ids.max())
    else:
        N = 0
    
    assert feats.ndim == 2 and feats.shape[0] == N, f"feats shape {feats.shape}, N={N}"
    assert pos.ndim == 2 and pos.shape == (N, 3), f"pos shape {pos.shape}, expected (N,3)"
    assert comp.ndim == 1 and comp.shape[0] == N, f"comp shape {comp.shape}, expected (N,)"

    # Column versions for concatenation into x
    comp_col = comp.view(-1, 1).float()          # (N,1)
    sv_ids = torch.arange(1, N + 1, dtype=torch.long)
    sv_ids_col = sv_ids.view(-1, 1).float()      # (N,1)

    # Final node features matrix
    x = torch.cat([feats, comp_col, pos, sv_ids_col], dim=1)

    assert len(features) == N, f"features len {len(features)} != N {N}"
    assert len(labels) == N, f"labels len {len(labels)} != N {N}"
    assert len(components) == N, f"components len {len(components)} != N {N}"
    assert len(centroids) == N and pos.shape[1] == 3, f"centroids must be (N,3), got {pos.shape}"

    # ---- 26-connectivity ----
    directions = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                if (dx > 0) or (dx == 0 and dy > 0) or (dx == 0 and dy == 0 and dz > 0):
                    directions.append((dx, dy, dz))

    adj = defaultdict(set)
    for dx, dy, dz in directions:
        # Align neighbor at +dx,+dy,+dz with current voxel by rolling the volume by (-dx,-dy,-dz)
        s0, s1, s2 = -dx, -dy, -dz
        rolled = np.roll(sv, shift=(s0, s1, s2), axis=(0, 1, 2))

        # Zero-out wrapped-in slices to prevent fake neighbors
        if s0 > 0:   rolled[:s0, :, :] = 0
        elif s0 < 0: rolled[s0:, :, :] = 0
        if s1 > 0:   rolled[:, :s1, :] = 0
        elif s1 < 0: rolled[:, s1:, :] = 0
        if s2 > 0:   rolled[:, :, :s2] = 0
        elif s2 < 0: rolled[:, :, s2:] = 0

        # Tighter mask: different labels AND both non-background
        mask = (sv != rolled) & (sv > 0) & (rolled > 0)
        if not np.any(mask):
            continue

        a_ids = sv[mask]
        b_ids = rolled[mask]

        for u, v in zip(a_ids.ravel(), b_ids.ravel()):
            u0 = int(u - 1); v0 = int(v - 1)
            if u0 != v0:
                adj[u0].add(v0)
                adj[v0].add(u0)

    # ---- Build edge_index
    if adj:
        edges = [[u, v] for u, nbrs in adj.items() for v in nbrs]
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_index, _ = coalesce(edge_index, None, N)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, y=y, comp=comp, pos=pos, sv_ids=sv_ids, pid=pid)
    
    print(f"Graph created with {data.num_nodes} nodes and {data.num_edges} edges")
    print(f"Lesion precentage: {data.y.sum().item()/data.num_nodes:.2%}")  # type: ignore
    
    return data