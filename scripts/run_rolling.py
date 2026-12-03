"""Rolling retraining with XGBoost (local93): can recent data fix the post-43 collapse?

Usage: python -m scripts.run_rolling [LABEL_DELAY]
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from src.data.dataset import load_elliptic
from src.models.baselines import build_xgboost
from src.training.train import RESULTS, _regimes
from src.utils.logger import get_logger
from src.utils.metrics import evaluate_binary
from src.utils.seed import set_seed

SEEDS = [42, 1, 2]
DELAY = int(sys.argv[1]) if len(sys.argv) > 1 else 1  # labels from step t-DELAY and earlier are known
WINDOWS = {"static": None, "w5": 5, "w10": 10}
STEPS = range(35, 50)


def run(data, key, width, seed):
    X, y, ts = data.x.numpy()[:, :93], data.y.numpy(), data.time_step.numpy()
    labeled = y != 2
    probs = np.zeros(len(y))
    per_step = {}
    for t in STEPS:
        if key == "static":
            tr = data.train_mask.numpy()
        else:
            end = t - DELAY
            start = 1 if width == 0 else end - width + 1
            tr = labeled & (ts >= start) & (ts <= end)
        te_t = data.test_mask.numpy() & (ts == t)
        model = build_xgboost(y[tr], seed=seed)
        model.set_params(subsample=0.8, colsample_bytree=0.8)
        model.fit(X[tr], y[tr])
        probs[te_t] = model.predict_proba(X[te_t])[:, 1]
        if (y[te_t] == 1).sum() > 0:
            per_step[t] = round(evaluate_binary(y[te_t], probs[te_t])["f1"], 4)
        else:
            per_step[t] = None
    return probs, per_step


def _result_file(key, seed):
    f = RESULTS / f"rolling_d{DELAY}__{key}__s{seed}.json"
    if not f.exists() and DELAY == 1:  # original delay-1 runs used the old naming
        f = RESULTS / f"rolling__{key}__s{seed}.json"
    return f


def plot():
    plt.figure(figsize=(9, 4.5))
    for key in WINDOWS:
        curves = []
        for seed in SEEDS:
            f = _result_file(key, seed)
            if f.exists():
                ps = json.load(open(f))["per_step_f1"]
                curves.append([np.nan if ps[str(t)] is None else ps[str(t)] for t in STEPS])
        if curves:
            plt.plot(list(STEPS), np.nanmean(curves, axis=0), marker="o", label=key)
    plt.axvline(43, color="gray", linestyle="--", alpha=0.6)
    plt.xlabel("Test time step")
    plt.ylabel("Illicit-class F1 (threshold 0.5)")
    plt.title(f"Rolling retraining (XGBoost local93, label delay {DELAY})")
    plt.legend()
    plt.grid(alpha=0.3)
    out = RESULTS.parent / "figures" / f"rolling_retraining_d{DELAY}.png"
    out.parent.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print("Saved", out)


def main():
    log = get_logger("train")
    data = load_elliptic()
    y, ts = data.y.numpy(), data.time_step.numpy()
    te = data.test_mask.numpy()
    for key, width in WINDOWS.items():
        for seed in SEEDS:
            name = f"rolling_d{DELAY}__{key}__s{seed}"
            if (RESULTS / f"{name}.json").exists():
                log.info("skip %s", name)
                continue
            set_seed(seed)
            probs, per_step = run(data, key, width, seed)
            result = {
                "name": name, "group": f"rolling_d{DELAY}__{key}", "model": "xgboost_rolling",
                "features": "local93", "seed": seed, "delay": DELAY,
                "test_at_0.5": {k: round(v, 4) for k, v in evaluate_binary(y[te], probs[te], 0.5).items()},
                "regimes": _regimes(y, probs, te, ts, 0.5),
                "per_step_f1": per_step,
            }
            json.dump(result, open(RESULTS / f"{name}.json", "w"), indent=2)
            log.info("RESULT %s: %s", name, result["regimes"])
    plot()


if __name__ == "__main__":
    main()