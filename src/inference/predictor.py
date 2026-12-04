"""Load saved models, find demo-worthy transactions, predict, explain, compare."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import degree, k_hop_subgraph, to_undirected

from src.data.dataset import load_elliptic
from src.explainability.explainer import FEATURE_COLS, explain_node, load_model, occlusion_node
CKPT = Path(__file__).resolve().parents[2] / "outputs" / "checkpoints"
LABELS = {0: "licit", 1: "illicit"}


@lru_cache(maxsize=1)
def get_data():
    return load_elliptic()


@lru_cache(maxsize=1)
def _undirected_edges():
    return to_undirected(get_data().edge_index)


def available_models():
    return sorted(p.stem.replace("_best", "") for p in CKPT.glob("*_best.pt"))


@lru_cache(maxsize=8)
def get_full_probs(name):
    """Illicit probability for every node, from one full-graph forward pass."""
    model, cfg, mean, std = load_model(name)
    data = get_data()
    x = (data.x[:, FEATURE_COLS[cfg["features"]]] - mean) / std
    ei = _undirected_edges() if cfg.get("undirected", True) else data.edge_index
    with torch.no_grad():
        return F.softmax(model(x, ei), dim=1)[:, 1].numpy()


@lru_cache(maxsize=32)
def find_demo_nodes(name, step_lo=35, step_hi=42, min_size=8, max_size=40, top=40):
    """Highest-risk labeled test transactions whose 2-hop neighborhood has a viewable size."""
    data = get_data()
    probs = get_full_probs(name)
    ei = _undirected_edges()
    deg = degree(ei[0], data.num_nodes)
    ts = data.time_step

    ok = data.test_mask & (deg >= 3) & (ts >= step_lo) & (ts <= step_hi)
    cand = torch.nonzero(ok).flatten().numpy()
    cand = cand[np.argsort(-probs[cand])]

    out = []
    for n in cand[:3000]:  # cap the search so the app stays responsive
        subset, _, _, _ = k_hop_subgraph(int(n), 2, ei, num_nodes=data.num_nodes)
        if min_size <= len(subset) <= max_size:
            out.append({
                "node_idx": int(n),
                "time_step": int(ts[n]),
                "risk": float(probs[n]),
                "truth": LABELS[int(data.y[n])],
                "size": int(len(subset)),
            })
        if len(out) >= top:
            break
    return out


def compare_models(node_idx):
    """Illicit probability for this node from XGBoost and every saved GNN."""
    data = get_data()
    out = {}
    for fs, cols in (("local93", slice(0, 93)), ("all165", slice(None))):
        p = CKPT / f"xgboost_{fs}.pkl"
        if p.exists():
            m = joblib.load(p)
            out[f"xgboost_{fs}"] = float(
                m.predict_proba(data.x[node_idx:node_idx + 1, cols].numpy())[0, 1]
            )
    for name in available_models():
        out[name] = float(get_full_probs(name)[node_idx])
    return out


def explain(name, node_idx, method="occlusion", epochs=100):
    if method == "occlusion":
        return occlusion_node(name, node_idx, hops=2, data=get_data())
    r = explain_node(name, node_idx, hops=2, epochs=epochs, data=get_data())
    r["method"] = "gnnexplainer"
    return r