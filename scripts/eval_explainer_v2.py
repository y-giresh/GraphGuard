"""Compare occlusion vs GNNExplainer: fidelity, agreement, and a fixed model-randomization check.

Usage: python -m scripts.eval_explainer_v2 [checkpoint_name]   (default: graphsage_ce_local93)
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch_geometric.utils import k_hop_subgraph, to_undirected

from scripts.eval_explainer import (FRACS, N_NODES, N_RANDOM, RESULTS, center_prob,
                                    explain_edges, fidelity, jaccard, pair_structure,
                                    topk_set, with_pairs)
from src.data.dataset import load_elliptic
from src.explainability.explainer import FEATURE_COLS, load_model
from src.models.gnn import build_gnn

RAND_EXPLAINER_SEED = 7  # different from the trained model's seed (0)


def occlusion_scores(model, x, ei, inv, c):
    """Drop in center probability when each undirected edge pair is removed (deterministic)."""
    p_full = center_prob(model, x, ei, c)
    n = inv.max() + 1
    scores = np.zeros(n)
    for j in range(n):
        sel = np.zeros(n, dtype=bool)
        sel[j] = True
        scores[j] = p_full - center_prob(model, x, with_pairs(ei, inv, ~sel), c)
    return scores


def sp(a, b):
    return spearmanr(a, b)[0]  # NaN if an input is constant; pandas mean skips NaN


def main(name):
    data = load_elliptic()
    model, cfg, mean, std = load_model(name)
    x_all = (data.x[:, FEATURE_COLS[cfg["features"]]] - mean) / std
    ei_all = to_undirected(data.edge_index)
    with torch.no_grad():
        probs = F.softmax(model(x_all, ei_all), dim=1)[:, 1].numpy()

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

    rows = []
    for i, (n, subset, ei, c) in enumerate(picked, 1):
        x = x_all[subset]
        p_full = center_prob(model, x, ei, c)

        g_trained = explain_edges(model, x, ei, c, seed=0)
        g_rand = explain_edges(rand_model, x, ei, c, seed=RAND_EXPLAINER_SEED)
        g_score, inv, touch = pair_structure(ei, g_trained, c)
        g_score_r, _, _ = pair_structure(ei, g_rand, c)

        o_score = occlusion_scores(model, x, ei, inv, c)
        o_score_r = occlusion_scores(rand_model, x, ei, inv, c)
        npairs = len(o_score)

        row = {"node": n, "pairs": npairs,
               "agree_expl_occ": sp(g_score, o_score),
               "rand_gnnexpl": sp(g_score, g_score_r),
               "rand_gnnexpl_jac": jaccard(topk_set(g_score), topk_set(g_score_r)),
               "rand_occ": sp(o_score, o_score_r),
               "rand_occ_jac": jaccard(topk_set(o_score), topk_set(o_score_r)),
               "touch_vs_gnnexpl": sp(touch.astype(float), g_score),
               "touch_vs_occ": sp(touch.astype(float), o_score)}

        orders = {"occ": np.argsort(-o_score), "gexp": np.argsort(-g_score),
                  "ctr": np.argsort(-(touch + 1e-3 * rng.random(npairs)))}
        for f in FRACS:
            k = max(1, round(f * npairs))
            for tag, order in orders.items():
                row[f"{tag}_plus_{f}"], row[f"{tag}_minus_{f}"] = fidelity(
                    model, x, ei, inv, c, p_full, order, k)
            rp = [fidelity(model, x, ei, inv, c, p_full, rng.permutation(npairs), k)
                  for _ in range(N_RANDOM)]
            row[f"rnd_plus_{f}"] = float(np.mean([a for a, _ in rp]))
            row[f"rnd_minus_{f}"] = float(np.mean([b for _, b in rp]))
        rows.append(row)
        print(f"  [{i}/{len(picked)}] node {n} done")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"explainer_eval_v2_{name}.csv", index=False)

    tags = ["occ", "gexp", "ctr", "rnd"]
    print("\nFidelity, mean drop in illicit probability  (fid+: higher is better, fid-: lower is better)")
    print(f"{'frac':>5} | " + " ".join(f"{'fid+ ' + t:>10}" for t in tags) + " | "
          + " ".join(f"{'fid- ' + t:>10}" for t in tags))
    summary = {"model": name, "n_nodes": len(df), "fidelity": {}}
    for f in FRACS:
        plus = {t: df[f"{t}_plus_{f}"].mean() for t in tags}
        minus = {t: df[f"{t}_minus_{f}"].mean() for t in tags}
        print(f"{f:>5.0%} | " + " ".join(f"{plus[t]:10.3f}" for t in tags) + " | "
              + " ".join(f"{minus[t]:10.3f}" for t in tags))
        summary["fidelity"][str(f)] = {"plus": {k: round(v, 4) for k, v in plus.items()},
                                       "minus": {k: round(v, 4) for k, v in minus.items()}}

    chk = {k: round(float(df[k].mean()), 3) for k in
           ["agree_expl_occ", "rand_gnnexpl", "rand_gnnexpl_jac", "rand_occ", "rand_occ_jac",
            "touch_vs_gnnexpl", "touch_vs_occ"]}
    summary["checks"] = chk
    print("\nAgreement and structure checks (mean over nodes)")
    print(f"  GNNExplainer vs occlusion (Spearman):               {chk['agree_expl_occ']}")
    print(f"  GNNExplainer trained vs random model (seed 7):      Spearman {chk['rand_gnnexpl']}, top-20% Jaccard {chk['rand_gnnexpl_jac']}")
    print(f"  Occlusion trained vs random model:                  Spearman {chk['rand_occ']}, top-20% Jaccard {chk['rand_occ_jac']}")
    print(f"  'Touches center' flag vs GNNExplainer / occlusion:  {chk['touch_vs_gnnexpl']} / {chk['touch_vs_occ']}")
    json.dump(summary, open(RESULTS / f"explainer_eval_v2_{name}.json", "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "graphsage_ce_local93")