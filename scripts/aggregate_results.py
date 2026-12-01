"""Group runs, report mean ± std overall and before/after the step-43 shift."""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "outputs" / "results"


def flatten(r):
    row = {"group": r.get("group", r["name"]), "seed": r["seed"],
           "f1": r["test_at_0.5"]["f1"], "pr_auc": r["test_at_0.5"]["pr_auc"]}
    for reg in ("pre43", "post43"):
        m = r.get("regimes", {}).get(reg, {})
        row[f"{reg}_f1"], row[f"{reg}_pr_auc"] = m.get("f1"), m.get("pr_auc")
    return row


def main():
    rows = []
    for f in R.glob("*.json"):
        r = json.load(open(f))
        if "test_at_0.5" in r:
            rows.append(flatten(r))
    df = pd.DataFrame(rows)
    cols = ["f1", "pr_auc", "pre43_f1", "pre43_pr_auc", "post43_f1", "post43_pr_auc"]
    g = df.groupby("group")[cols].agg(["mean", "std"])
    out = pd.DataFrame({"runs": df.groupby("group").size()})
    for c in cols:
        out[c] = [f"{m:.3f} ± {0 if pd.isna(s) else s:.3f}" for m, s in zip(g[c]["mean"], g[c]["std"])]
    out = out.sort_values("group")
    print(out.to_string())
    out.to_csv(R / "summary.csv")


if __name__ == "__main__":
    main()