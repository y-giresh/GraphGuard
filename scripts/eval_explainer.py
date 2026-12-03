"""Evaluate GNNExplainer: fidelity vs baselines, stability, and a model-randomization check.

Usage: python -m scripts.eval_explainer [checkpoint_name]   (default: graphsage_local93)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import k_hop_subgraph, to_undirected

from src.data.dataset import load_elliptic
from src.explainability.explainer import FEATURE_COLS, load_model
from src.models.gnn import build_gnn

RESULTS = Path(__file__).resolve().parents[1] / "outputs" / "results"
N_NODES, EPOCHS, N_RANDOM = 40, 100, 30
FRACS = [0.1, 0.2, 0.3, 0.5]  # fraction of (undirected) edges kept/removed


def center_prob(model, x, ei, c):
    model.eval()
    with torch.no_grad():
        return float(F.softmax(model(x, ei), dim=1)[c, 1])


def explain_edges(model, x, ei, c, seed):
    torch.manual_seed(seed)
    explainer = Explainer(
        model=model, algorithm=GNNExplainer(epochs=EPOCHS),
        explanation_type="model", node_mask_type="attributes", edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
    )
    return explainer(x, ei, index=c).edge_mask.detach().numpy()


def pair_structure(ei, mask, c):
    """Collapse both directions of each edge: per-pair score, pair index of each edge, touches-center flag."""
    e = ei.numpy().astype(np.int64)
    m = e.max() + 1
    u, v = np.minimum(e[0], e[1]), np.maximum(e[0], e[1])
    uniq, inv = np.unique(u * m + v, return_inverse=True)
    score = np.zeros(len(uniq))
    np.maximum.at(score, inv, mask)
    touch = ((uniq // m) == c) | ((uniq % m) == c)
    return score, inv, touch


def with_pairs(ei, inv, sel):
    return ei[:, torch.from_numpy(sel[inv])]


def fidelity(model, x, ei, inv, c, p_full, order, k):
    sel = np.zeros(inv.max() + 1, dtype=bool)
    sel[order[:k]] = True
    fid_plus = p_full - center_prob(model, x, with_pairs(ei, inv, ~sel), c)   # remove important: want high
    fid_minus = p_full - center_prob(model, x, with_pairs(ei, inv, sel), c)   # keep only important: want low
    return fid_plus, fid_minus


def topk_set(score, frac=0.2):
    k = max(1, round(frac * len(score)))
    return set(np.argsort(-score)[:k])


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def main(name):
    data = load_elliptic()
    model, cfg, mean, std = load_model(name)
    x_all = (data.x[:, FEATURE_COLS[cfg["features"]]] - mean) / std
    ei_all = to_undirected(data.edge_index)
    with torch.no_grad():
        probs = F.softmax(model(x_all, ei_all), dim=1)[:, 1].numpy()

    # pick flagged test nodes with a viewable neighborhood
    ts = data.time_step.numpy()
    cand = np.where(data.test_mask.numpy() & (ts >= 35) & (ts <= 42) & (probs >= 0.5))[0]
    rng = np.random.default_rng(0)
    rng.shuffle(cand)
    picked = []
    for n in cand:
        subset, sub_ei, mapping, _ = k_hop_subgraph(int(n), 2, ei_all, relabel_nodes=True,
                                                     num_nodes=data.num_nodes)
        if 8 <= len(subset) <= 40 and sub_ei.size(1) > 0:
            picked.append((int(n), subset, sub_ei, int(mapping)))
        if len(picked) >= N_NODES:
            break
    print(f"Evaluating {len(picked)} nodes on model '{name}'")

    torch.manual_seed(123)
    rand_model = build_gnn(cfg, in_dim=x_all.size(1))
    rand_model.eval()

    rows, max_gap = [], 0.0
    for i, (n, subset, ei, c) in enumerate(picked, 1):
        x = x_all[subset]
        p_full = center_prob(model, x, ei, c)
        max_gap = max(max_gap, abs(p_full - probs[n]))  # subgraph must reproduce full-graph prediction

        s1 = explain_edges(model, x, ei, c, seed=0)
        s2 = explain_edges(model, x, ei, c, seed=1)
        sr = explain_edges(rand_model, x, ei, c, seed=0)
        score, inv, touch = pair_structure(ei, s1, c)
        score2, _, _ = pair_structure(ei, s2, c)
        score_r, _, _ = pair_structure(ei, sr, c)
        npairs = len(score)

        row = {"node": n, "pairs": npairs, "p_full": round(p_full, 4),
               "stab_spearman": spearmanr(score, score2)[0],
               "stab_jaccard": jaccard(topk_set(score), topk_set(score2)),
               "rand_spearman": spearmanr(score, score_r)[0],
               "rand_jaccard": jaccard(topk_set(score), topk_set(score_r))}

        order_exp = np.argsort(-score)
        order_center = np.argsort(-(touch + 1e-3 * rng.random(npairs)))
        for f in FRACS:
            k = max(1, round(f * npairs))
            row[f"exp_plus_{f}"], row[f"exp_minus_{f}"] = fidelity(model, x, ei, inv, c, p_full, order_exp, k)
            row[f"ctr_plus_{f}"], row[f"ctr_minus_{f}"] = fidelity(model, x, ei, inv, c, p_full, order_center, k)
            rp = [fidelity(model, x, ei, inv, c, p_full, rng.permutation(npairs), k) for _ in range(N_RANDOM)]
            row[f"rnd_plus_{f}"] = float(np.mean([a for a, _ in rp]))
            row[f"rnd_minus_{f}"] = float(np.mean([b for _, b in rp]))
        rows.append(row)
        print(f"  [{i}/{len(picked)}] node {n} done")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"explainer_eval_{name}.csv", index=False)

    print(f"\nMax |subgraph prob - full-graph prob|: {max_gap:.2e}  (should be ~0)")
    print("\nFidelity, mean over nodes (drop in illicit probability)")
    print(f"{'kept/removed':>13} | {'fid+ expl':>9} {'fid+ ctr':>9} {'fid+ rnd':>9} | "
          f"{'fid- expl':>9} {'fid- ctr':>9} {'fid- rnd':>9} | win% vs rnd (+/-)")
    summary = {"model": name, "n_nodes": len(df), "fidelity": {}}
    for f in FRACS:
        m = {k: df[f"{k}_{f}"].mean() for k in
             ("exp_plus", "ctr_plus", "rnd_plus", "exp_minus", "ctr_minus", "rnd_minus")}
        win_p = (df[f"exp_plus_{f}"] > df[f"rnd_plus_{f}"]).mean()
        win_m = (df[f"exp_minus_{f}"] < df[f"rnd_minus_{f}"]).mean()
        print(f"{f:>13.0%} | {m['exp_plus']:9.3f} {m['ctr_plus']:9.3f} {m['rnd_plus']:9.3f} | "
              f"{m['exp_minus']:9.3f} {m['ctr_minus']:9.3f} {m['rnd_minus']:9.3f} | "
              f"{win_p:.0%} / {win_m:.0%}")
        summary["fidelity"][str(f)] = {**{k: round(v, 4) for k, v in m.items()},
                                       "win_plus": round(win_p, 3), "win_minus": round(win_m, 3)}

    summary["stability"] = {"spearman": round(df.stab_spearman.mean(), 3),
                            "top20_jaccard": round(df.stab_jaccard.mean(), 3)}
    summary["randomized_model"] = {"spearman": round(df.rand_spearman.mean(), 3),
                                   "top20_jaccard": round(df.rand_jaccard.mean(), 3)}
    print(f"\nStability (2 explainer seeds):   Spearman {summary['stability']['spearman']}, "
          f"top-20% Jaccard {summary['stability']['top20_jaccard']}")
    print(f"Vs randomized model:             Spearman {summary['randomized_model']['spearman']}, "
          f"top-20% Jaccard {summary['randomized_model']['top20_jaccard']}")
    json.dump(summary, open(RESULTS / f"explainer_eval_{name}.json", "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "graphsage_local93")