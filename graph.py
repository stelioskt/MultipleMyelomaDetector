import torch
from torch_geometric.data import Data
from collections import defaultdict
import numpy as np
import os

def build_graph(supervoxels, features, labels, components, centroids, pid):
    x = torch.tensor(features, dtype=torch.float)
    y = torch.tensor(np.array(labels, dtype=np.int64), dtype=torch.long)
    comp = torch.tensor(components, dtype=torch.long)
    pos = torch.tensor(centroids, dtype=torch.float)

    adj = defaultdict(set)
    for axis in (0, 1, 2):
        rolled = np.roll(supervoxels, -1, axis=axis)
        boundary = (supervoxels != rolled)
        a_ids = supervoxels[boundary]
        b_ids = rolled[boundary]
        for u, v in zip(a_ids.flat, b_ids.flat):
            if u > 0 and v > 0 and u != v:
                adj[u-1].add(v-1)
                adj[v-1].add(u-1)

    edges = [[u, v] for u, nbrs in adj.items() for v in nbrs]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    
    num_nodes = int(supervoxels.max())
    sv_ids = torch.arange(1, num_nodes + 1, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=y, comp=comp, pos=pos, sv_ids=sv_ids, pid=pid)