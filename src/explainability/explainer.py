"""Explain one transaction's prediction with GNNExplainer on its 2-hop subgraph."""
from pathlib import Path

import torch
import numpy as np
import torch.nn.functional as F
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import k_hop_subgraph, to_undirected

from src.data.dataset import load_elliptic
from src.models.gnn import build_gnn

CKPT = Path(__file__).resolve().parents[2] / "outputs" / "checkpoints"
FEATURE_COLS = {"all165": slice(None), "local93": slice(0, 93)}


def load_model(name):
    ckpt = torch.load(CKPT / f"{name}_best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    in_dim = ckpt["mean"].numel()
    model = build_gnn(cfg, in_dim)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt["mean"], ckpt["std"]


def explain_node(name, node_idx, hops=2, epochs=100, data=None):
    model, cfg, mean, std = load_model(name)
    data = data or load_elliptic()

    x = data.x[:, FEATURE_COLS[cfg["features"]]]
    x = (x - mean) / std
    edge_index = to_undirected(data.edge_index) if cfg.get("undirected", True) else data.edge_index

    # Work on the small k-hop subgraph so this runs fast
    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        node_idx, hops, edge_index, relabel_nodes=True, num_nodes=data.num_nodes
    )
    sub_x = x[subset]
    center = int(mapping)

    with torch.no_grad():
        probs = F.softmax(model(sub_x, sub_edge_index), dim=1)[:, 1]

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification",
                          task_level="node", return_type="raw"),
    )
    exp = explainer(sub_x, sub_edge_index, index=center)

    feat_importance = exp.node_mask[center].detach()
    top_feat = torch.topk(feat_importance, k=min(10, feat_importance.numel()))
    return {
        "node_idx": node_idx,
        "risk": float(probs[center]),
        "subset": subset,                     # global ids of subgraph nodes
        "node_risk": probs.numpy(),           # risk per subgraph node
        "edge_index": sub_edge_index,         # local ids
        "edge_mask": exp.edge_mask.detach(),  # importance per edge
        "center": center,
        "top_features": [(f"feature_{int(i)}", float(v)) for v, i in zip(top_feat.values, top_feat.indices)],
    }

def occlusion_node(name, node_idx, hops=2, data=None):
    """Deterministic edge importance: drop in the node's illicit probability when each edge is removed."""
    model, cfg, mean, std = load_model(name)
    data = data or load_elliptic()
    x = (data.x[:, FEATURE_COLS[cfg["features"]]] - mean) / std
    edge_index = to_undirected(data.edge_index) if cfg.get("undirected", True) else data.edge_index

    subset, sub_ei, mapping, _ = k_hop_subgraph(
        node_idx, hops, edge_index, relabel_nodes=True, num_nodes=data.num_nodes
    )
    sub_x, center = x[subset], int(mapping)

    with torch.no_grad():
        probs = F.softmax(model(sub_x, sub_ei), dim=1)[:, 1]
    p_full = float(probs[center])

    e = sub_ei.numpy().astype(np.int64)
    if e.shape[1] == 0:
        edge_score = torch.zeros(0)
    else:
        m = e.max() + 1
        key = np.minimum(e[0], e[1]) * m + np.maximum(e[0], e[1])
        uniq, inv = np.unique(key, return_inverse=True)
        inv = inv.reshape(-1)
        scores = np.zeros(len(uniq))
        for j in range(len(uniq)):
            keep = torch.from_numpy(inv != j)  # drop both directions of pair j
            with torch.no_grad():
                p = float(F.softmax(model(sub_x, sub_ei[:, keep]), dim=1)[center, 1])
            scores[j] = p_full - p
        edge_score = torch.tensor(scores[inv], dtype=torch.float)

    return {
        "method": "occlusion",
        "node_idx": node_idx,
        "risk": p_full,
        "subset": subset,
        "node_risk": probs.numpy(),
        "edge_index": sub_ei,
        "edge_mask": edge_score,   # signed: positive = this edge raises the risk
        "center": center,
        "top_features": [],
    }
    
if __name__ == "__main__":
    import sys
    name = sys.argv[1] if len(sys.argv) > 1 else "graphsage_local93"
    data = load_elliptic()
    # pick the highest-risk illicit test node as a demo
    idx = int(torch.nonzero(data.test_mask & (data.y == 1))[0])
    r = explain_node(name, idx, data=data)
    print("Node:", r["node_idx"], "| risk:", round(r["risk"], 3))
    print("Subgraph nodes:", len(r["subset"]), "| edges:", r["edge_index"].size(1))
    print("Top features:", r["top_features"][:5])