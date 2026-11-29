from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def build_logreg(seed: int = 42):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
    )


def build_xgboost(y_train, seed: int = 42):
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=neg / pos,   # handles class imbalance
        tree_method="hist",
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=seed,
    )