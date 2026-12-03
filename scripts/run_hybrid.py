"""Hybrid: XGBoost on [local93 features + frozen GraphSAGE embeddings], 3 seeds."""
import json

import numpy as np
import torch
from torch_geometric.utils import to_undirected

from src.data.dataset import load_elliptic
from src.models.baselines import build_xgboost
from src.models.gnn import build_gnn
from src.training.train import CKPT, RESULTS, _regimes
from src.utils.logger import get_logger
from src.utils.metrics import evaluate_binary
from src.utils.seed import set_seed

SEEDS = [42, 1, 2]


def main():
    log = get_logger("train")
    data = load_elliptic()
    y, ts = data.y.numpy(), data.time_step.numpy()
    tr, te = data.train_mask.numpy(), data.test_mask.numpy()
    ei = to_undirected(data.edge_index)

    for seed in SEEDS:
        group, name = "hybrid__graphsage_local93", f"hybrid__graphsage_local93__s{seed}"
        if (RESULTS / f"{name}.json").exists():
            log.info("skip %s", name)
            continue
        set_seed(seed)
        ckpt = torch.load(CKPT / "experiments" / f"e04_models_ce__modelgraphsage_featureslocal93_lossce__s{seed}_best.pt",
                          map_location="cpu", weights_only=False)
        model = build_gnn(ckpt["config"], in_dim=ckpt["mean"].numel())
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        x = (data.x[:, :93] - ckpt["mean"]) / ckpt["std"]
        with torch.no_grad():
            emb = model(x, ei, return_embedding=True).numpy()

        feats = np.hstack([data.x[:, :93].numpy(), emb])
        clf = build_xgboost(y[tr], seed=seed)
        clf.set_params(subsample=0.8, colsample_bytree=0.8)
        clf.fit(feats[tr], y[tr])
        probs = np.zeros(len(y))
        probs[te] = clf.predict_proba(feats[te])[:, 1]

        result = {
            "name": name, "group": group, "model": "hybrid", "features": "local93+emb", "seed": seed,
            "test_at_0.5": {k: round(v, 4) for k, v in evaluate_binary(y[te], probs[te], 0.5).items()},
            "regimes": _regimes(y, probs, te, ts, 0.5),
        }
        json.dump(result, open(RESULTS / f"{name}.json", "w"), indent=2)
        log.info("RESULT %s: %s", name, result["test_at_0.5"])


if __name__ == "__main__":
    main()