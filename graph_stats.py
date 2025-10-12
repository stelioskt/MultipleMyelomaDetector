import torch
from torch_geometric.utils import is_undirected, contains_self_loops, to_networkx
import networkx as nx
import random


def _eccentricity_safe(G_sub):
    """Compute eccentricity dict; handle single-node graphs gracefully."""
    if G_sub.number_of_nodes() == 0:
        return {}
    if G_sub.number_of_nodes() == 1:
        n = next(iter(G_sub.nodes()))
        return {n: 0}
    return nx.eccentricity(G_sub)

def _avg_shortest_path_length_safe(G_sub):
    if G_sub.number_of_nodes() <= 1:
        return 0.0
    try:
        return nx.average_shortest_path_length(G_sub)
    except Exception:
        # Fallback: sample-based estimate
        nodes = list(G_sub.nodes())
        k = min(64, len(nodes))
        samples = random.sample(nodes, k)
        dsum = 0
        cnt = 0
        for s in samples:
            lengths = nx.single_source_shortest_path_length(G_sub, s)
            dsum += sum(lengths.values())
            cnt += len(lengths) - 1
        return float(dsum / cnt) if cnt > 0 else 0.0

def _sampled_eccentricities(G_sub, k=128):
    nodes = list(G_sub.nodes())
    if not nodes:
        return {}
    k = min(k, len(nodes))
    seeds = random.sample(nodes, k)
    ecc_est = {}
    for s in seeds:
        lengths = nx.single_source_shortest_path_length(G_sub, s)
        maxlen = max(lengths.values()) if lengths else 0
        ecc_est[s] = maxlen
    return ecc_est

def summarize_graph(g,
                    max_nodes_exact: int = 4000,
                    sampling_nodes: int = 128,
                    compute_clustering: bool = True):
    """
    Returns a dict with extended graph statistics, including depth-like metrics.
    For directed graphs, depth metrics are computed on the largest weakly connected
    component of the undirected version (common for structural summaries).
    """
    out = {}

    # Basic counts
    N = g.num_nodes if g.num_nodes is not None else (g.x.size(0) if getattr(g, "x", None) is not None else None)
    E = g.edge_index.size(1) if getattr(g, "edge_index", None) is not None else 0
    feat_dim = g.x.size(1) if getattr(g, "x", None) is not None and g.x.dim() == 2 else None

    out.update(dict(
        nodes=N, edges=E, feature_dim=feat_dim
    ))

    # Degree stats (out-degree if directed)
    if getattr(g, "edge_index", None) is not None and N is not None:
        src = g.edge_index[0]
        deg = torch.bincount(src, minlength=N)
        out["degree_min"]  = int(deg.min().item())
        out["degree_max"]  = int(deg.max().item())
        out["degree_mean"] = float(deg.float().mean().item())
    else:
        out["degree_min"] = out["degree_max"] = out["degree_mean"] = None

    # Flags
    undirected = bool(is_undirected(g.edge_index)) if getattr(g, "edge_index", None) is not None else None
    self_loops = bool(contains_self_loops(g.edge_index)) if getattr(g, "edge_index", None) is not None else None
    out["undirected"] = undirected
    out["self_loops"] = self_loops

    # Density (ignores multi-edges)
    if N is not None and N > 1:
        max_edges = (N * (N - 1)) // 2 if undirected else N * (N - 1)
        out["density"] = float(E / max_edges) if max_edges > 0 else 0.0
    else:
        out["density"] = None

    # Labels
    if getattr(g, "y", None) is not None:
        y = g.y.view(-1)
        out["labels_count"] = int(y.numel())
        out["num_classes"]  = int(y.unique().numel())
    else:
        out["labels_count"] = None
        out["num_classes"]  = None

    # ==== Depth-like metrics via NetworkX ====
    # Build a simple graph for path metrics: remove self-loops; make undirected for structure.
    if getattr(g, "edge_index", None) is None or N is None:
        # No edges or nodes
        out.update(dict(
            components=0, largest_component_size=0,
            depth_min=None, depth_mean=None, depth_max=None,
            diameter=None, radius=None, avg_shortest_path_len=None
        ))
        return out

    try:
        # Use an undirected, simple graph for these metrics (common convention).
        G = to_networkx(g, to_undirected=True, remove_self_loops=True)
    except Exception as e:
        # Fallback manual build if to_networkx is unavailable/old
        G = nx.Graph()
        G.add_nodes_from(range(N))
        ei = g.edge_index.cpu().numpy()
        for u, v in zip(ei[0], ei[1]):
            if u != v:
                G.add_edge(int(u), int(v))

    # Connected components
    components = list(nx.connected_components(G))
    out["components"] = len(components)
    if len(components) == 0:
        out.update(dict(
            largest_component_size=0,
            depth_min=None, depth_mean=None, depth_max=None,
            diameter=None, radius=None, avg_shortest_path_len=None
        ))
        return out

    largest_nodes = max(components, key=len)
    out["largest_component_size"] = len(largest_nodes)
    Gc = G.subgraph(largest_nodes).copy()

    # Exact vs. sampled depending on size
    if Gc.number_of_nodes() <= max_nodes_exact:
        # Exact metrics
        ecc = _eccentricity_safe(Gc)  # node -> eccentricity (max shortest path)
        depth_vals = list(ecc.values()) if isinstance(ecc, dict) else [0]
        out["depth_min"]  = int(min(depth_vals)) if depth_vals else None
        out["depth_max"]  = int(max(depth_vals)) if depth_vals else None
        out["depth_mean"] = float(sum(depth_vals) / len(depth_vals)) if depth_vals else None

        # Graph-wide
        out["diameter"] = int(nx.diameter(Gc)) if Gc.number_of_nodes() > 1 else 0
        out["radius"]   = int(nx.radius(Gc)) if Gc.number_of_nodes() > 1 else 0
        out["avg_shortest_path_len"] = float(_avg_shortest_path_length_safe(Gc))
    else:
        # Sampled approximations for large graphs
        ecc_est = _sampled_eccentricities(Gc, k=sampling_nodes)
        depth_vals = list(ecc_est.values()) if ecc_est else [0]
        out["depth_min"]  = int(min(depth_vals)) if depth_vals else None
        out["depth_max"]  = int(max(depth_vals)) if depth_vals else None
        out["depth_mean"] = float(sum(depth_vals) / len(depth_vals)) if depth_vals else None

        # For diameter/radius we report approximations from sampled eccentricities
        out["diameter"] = int(max(depth_vals)) if depth_vals else None
        out["radius"]   = int(min(depth_vals)) if depth_vals else None
        out["avg_shortest_path_len"] = None  # could estimate similarly; left None to avoid heavy pass

    # Optional: clustering coefficients (only meaningful on simple, undirected)
    if compute_clustering:
        try:
            out["avg_clustering"] = float(nx.average_clustering(Gc))
            # Transitivity (global clustering)
            out["transitivity"] = float(nx.transitivity(Gc))
        except Exception:
            out["avg_clustering"] = None
            out["transitivity"] = None

    return out


# ==== Example usage ====
graph_name = "Results/Graphs/Patient_116.pt"
g = torch.load(graph_name, weights_only=False)

summary = summarize_graph(g)
print("=== Extended PyG Graph Summary ===")
for k, v in summary.items():
    print(f"{k}: {v}")