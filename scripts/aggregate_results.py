"""Merge baselines and GNN runs into one table (mean/std over seeds)."""
import json
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / "outputs" / "results"
METRICS = ["precision", "recall", "f1", "pr_auc", "roc_auc"]

rows = []
for f in R.glob("*.json"):
    r = json.load(open(f))
    rows.append({"model": r["model"], "features": r["features"], "seed": r["seed"], **r["test_at_0.5"]})
gnn = pd.DataFrame(rows)

summary = gnn.groupby(["model", "features"])[METRICS].agg(["mean", "std"]).round(3)
summary["runs"] = gnn.groupby(["model", "features"]).size()
print("\nGNN results (test, threshold 0.5):\n", summary.to_string())

base = pd.read_csv(R / "baselines.csv")
print("\nBaselines (single run):\n", base.to_string(index=False))

summary.to_csv(R / "gnn_summary.csv")