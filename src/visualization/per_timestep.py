"""Per-time-step test F1: XGBoost vs saved GNN predictions."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data.dataset import load_elliptic
from src.models.baselines import build_xgboost
from src.utils.metrics import evaluate_binary

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"


def main(gnn_names):
    data = load_elliptic()
    X, y, ts = data.x.numpy(), data.y.numpy(), data.time_step.numpy()
    tr, te = data.train_mask.numpy(), data.test_mask.numpy()

    xgb = build_xgboost(y[tr])
    xgb.fit(X[tr][:, :93], y[tr])
    curves = {"xgboost_local93": xgb.predict_proba(X[:, :93])[:, 1]}
    for n in gnn_names:
        curves[n] = np.load(RESULTS / f"{n}_probs.npy")

    steps = np.arange(35, 50)
    plt.figure(figsize=(9, 4.5))
    for name, probs in curves.items():
        f1s = []
        for s in steps:
            m = te & (ts == s)
            if (y[m] == 1).sum() == 0:
                f1s.append(np.nan)  # no illicit nodes -> F1 undefined
            else:
                f1s.append(evaluate_binary(y[m], probs[m])["f1"])
        plt.plot(steps, f1s, marker="o", label=name)
    plt.xlabel("Test time step")
    plt.ylabel("Illicit-class F1 (threshold 0.5)")
    plt.title("Where models fail over time")
    plt.legend()
    plt.grid(alpha=0.3)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "per_timestep_f1.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main(sys.argv[1:] or ["graphsage_local93"])