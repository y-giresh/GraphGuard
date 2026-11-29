"""Train Logistic Regression and XGBoost on the temporal split."""
import joblib
import pandas as pd
from pathlib import Path

from src.data.dataset import load_elliptic
from src.models.baselines import build_logreg, build_xgboost
from src.utils.logger import get_logger
from src.utils.metrics import evaluate_binary
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "outputs" / "checkpoints"
RESULTS = ROOT / "outputs" / "results"
LOCAL_FEATURES = 93  # first 93 columns are per-transaction features; the rest are neighbor aggregates

FEATURE_SETS = {"all165": slice(None), "local93": slice(0, LOCAL_FEATURES)}


def main():
    set_seed(42)
    CKPT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = get_logger("train")

    data = load_elliptic()
    X, y = data.x.numpy(), data.y.numpy()
    tr, te = data.train_mask.numpy(), data.test_mask.numpy()
    log.info("Train=%d  Test=%d", tr.sum(), te.sum())

    rows = []
    for fs_name, cols in FEATURE_SETS.items():
        Xtr, ytr = X[tr][:, cols], y[tr]
        Xte, yte = X[te][:, cols], y[te]
        models = {
            "logreg": build_logreg(),
            "xgboost": build_xgboost(ytr),
        }
        for name, model in models.items():
            log.info("Training %s on %s features", name, fs_name)
            model.fit(Xtr, ytr)
            probs = model.predict_proba(Xte)[:, 1]
            m = evaluate_binary(yte, probs)
            log.info("%s/%s: %s", name, fs_name, {k: round(v, 4) for k, v in m.items()})
            joblib.dump(model, CKPT / f"{name}_{fs_name}.pkl")
            rows.append({"model": name, "features": fs_name, **m})

    df = pd.DataFrame(rows).round(4)
    df.to_csv(RESULTS / "baselines.csv", index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()