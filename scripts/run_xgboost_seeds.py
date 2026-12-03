"""XGBoost over several seeds, with the same pre/post-43 metrics as the GNN runs."""
import json

import numpy as np

from src.data.dataset import load_elliptic
from src.models.baselines import build_xgboost
from src.training.train import RESULTS, _regimes
from src.utils.logger import get_logger
from src.utils.metrics import evaluate_binary
from src.utils.seed import set_seed

SEEDS = [42, 1, 2]
FEATURES = {"local93": slice(0, 93), "all165": slice(None)}


def main():
    log = get_logger("train")
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = load_elliptic()
    X, y, ts = data.x.numpy(), data.y.numpy(), data.time_step.numpy()
    tr, te = data.train_mask.numpy(), data.test_mask.numpy()

    for fs, cols in FEATURES.items():
        group = f"xgb_seeds__{fs}"
        for seed in SEEDS:
            name = f"{group}__s{seed}"
            if (RESULTS / f"{name}.json").exists():
                log.info("skip %s", name)
                continue
            set_seed(seed)
            model = build_xgboost(y[tr], seed=seed)
            model.set_params(subsample=0.8, colsample_bytree=0.8)
            model.fit(X[tr][:, cols], y[tr])
            probs = np.zeros(len(y))
            probs[te] = model.predict_proba(X[te][:, cols])[:, 1]

            result = {
                "name": name, "group": group, "model": "xgboost",
                "features": fs, "seed": seed,
                "test_at_0.5": {k: round(v, 4) for k, v in evaluate_binary(y[te], probs[te], 0.5).items()},
                "regimes": _regimes(y, probs, te, ts, 0.5),
            }
            json.dump(result, open(RESULTS / f"{name}.json", "w"), indent=2)
            log.info("RESULT %s: %s", name, result["test_at_0.5"])


if __name__ == "__main__":
    main()