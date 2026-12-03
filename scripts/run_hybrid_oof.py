"""Stacked hybrid: XGBoost on [local93 + out-of-fold GraphSAGE probability], 3 seeds."""
import json

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.model_selection import StratifiedKFold
from torch_geometric.utils import to_undirected

from src.data.dataset import load_elliptic
from src.models.baselines import build_xgboost
from src.models.gnn import build_gnn
from src.training.train import RESULTS, _regimes
from src.utils.logger import get_logger
from src.utils.metrics import evaluate_binary
from src.utils.seed import set_seed

SEEDS = [42, 1, 2]
K = 5
EPOCHS = 100


def train_fold(cfg, x, ei, y, idx):
    model = build_gnn(cfg, x.size(1))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 0.005),
                           weight_decay=cfg.get("weight_decay", 5e-4))
    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        F.cross_entropy(model(x, ei)[idx], y[idx]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return F.softmax(model(x, ei), dim=1)[:, 1].numpy()


def main():
    log = get_logger("train")
    cfg = yaml.safe_load(open("configs/graphsage.yaml"))
    data = load_elliptic()
    y_t, y, ts = data.y, data.y.numpy(), data.time_step.numpy()
    tr, te = data.train_mask.numpy(), data.test_mask.numpy()
    ei = to_undirected(data.edge_index)

    x = data.x[:, :93].clone()
    mean = x[data.train_mask].mean(0)
    std = x[data.train_mask].std(0).clamp(min=1e-6)
    xs = (x - mean) / std

    tr_idx = np.where(tr)[0]
    for seed in SEEDS:
        group, name = "hybrid_oof__graphsage_local93", f"hybrid_oof__graphsage_local93__s{seed}"
        if (RESULTS / f"{name}.json").exists():
            log.info("skip %s", name)
            continue
        set_seed(seed)
        gnn_prob = np.zeros(len(y))
        test_acc = np.zeros(len(y))
        skf = StratifiedKFold(K, shuffle=True, random_state=seed)
        for k, (a, b) in enumerate(skf.split(tr_idx, y[tr_idx])):
            log.info("%s fold %d/%d", name, k + 1, K)
            probs = train_fold(cfg, xs, ei, y_t, torch.tensor(tr_idx[a]))
            gnn_prob[tr_idx[b]] = probs[tr_idx[b]]
            test_acc += probs / K
        gnn_prob[te] = test_acc[te]

        feats = np.hstack([x.numpy(), gnn_prob[:, None]])
        clf = build_xgboost(y[tr], seed=seed)
        clf.set_params(subsample=0.8, colsample_bytree=0.8)
        clf.fit(feats[tr], y[tr])
        probs = np.zeros(len(y))
        probs[te] = clf.predict_proba(feats[te])[:, 1]

        result = {
            "name": name, "group": group, "model": "hybrid_oof",
            "features": "local93+oof_prob", "seed": seed,
            "test_at_0.5": {k: round(v, 4) for k, v in evaluate_binary(y[te], probs[te], 0.5).items()},
            "regimes": _regimes(y, probs, te, ts, 0.5),
        }
        json.dump(result, open(RESULTS / f"{name}.json", "w"), indent=2)
        log.info("RESULT %s: %s", name, result["test_at_0.5"])


if __name__ == "__main__":
    main()