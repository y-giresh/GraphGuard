"""Full-batch GNN training on the Elliptic temporal split."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected

from src.data.dataset import load_elliptic
from src.models.gnn import build_gnn
from src.utils.logger import get_logger
from src.utils.metrics import evaluate_binary
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "outputs" / "checkpoints"
RESULTS = ROOT / "outputs" / "results"

FEATURE_COLS = {"all165": slice(None), "local93": slice(0, 93)}
SHUTDOWN_STEP = 43  # regime change visible in the per-time-step plot


def _probs(model, x, edge_index):
    model.eval()
    with torch.no_grad():
        return F.softmax(model(x, edge_index), dim=1)[:, 1].numpy()


def _best_threshold(y_true, y_prob):
    grid = np.linspace(0.05, 0.95, 19)
    scores = [evaluate_binary(y_true, y_prob, t)["f1"] for t in grid]
    return float(grid[int(np.argmax(scores))])


def _loss_fn(cfg, y_fit):
    """weighted_ce (default), ce (unweighted), or focal."""
    kind = cfg.get("loss", "weighted_ce")
    pos, neg = int((y_fit == 1).sum()), int((y_fit == 0).sum())
    weight = torch.tensor([1.0, neg / pos]) if kind == "weighted_ce" else None
    gamma = cfg.get("focal_gamma", 2.0)

    def fn(logits, target):
        if kind in ("weighted_ce", "ce"):
            return F.cross_entropy(logits, target, weight=weight)
        if kind == "focal":
            ce = F.cross_entropy(logits, target, reduction="none")
            pt = torch.exp(-ce)
            return ((1 - pt) ** gamma * ce).mean()
        raise ValueError(f"Unknown loss: {kind}")

    return fn


def _regimes(y, probs, mask, ts, thr):
    """Metrics before and after the step-43 regime change (test nodes only)."""
    out = {}
    for tag, sel in (("pre43", ts < SHUTDOWN_STEP), ("post43", ts >= SHUTDOWN_STEP)):
        m = mask & sel
        if (y[m] == 1).sum() == 0 or (y[m] == 0).sum() == 0:
            continue
        out[tag] = {k: round(v, 4) for k, v in evaluate_binary(y[m], probs[m], thr).items()}
    return out


def train_gnn(cfg):
    set_seed(cfg.get("seed", 42))
    # experiment-sweep runs go in a subfolder so the app's model list stays clean
    ckpt_dir = CKPT / "experiments" if cfg.get("group") else CKPT
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = cfg.get("name") or f"{cfg['model']}_{cfg['features']}"
    log = get_logger("train")
    log.info("=== Run: %s | config: %s", name, cfg)

    data = load_elliptic()
    val_first = cfg.get("val_first_step", 30)
    fit_mask = data.train_mask & (data.time_step < val_first)
    val_mask = data.train_mask & (data.time_step >= val_first)
    test_mask = data.test_mask
    log.info("fit=%d val=%d test=%d", fit_mask.sum(), val_mask.sum(), test_mask.sum())

    x = data.x[:, FEATURE_COLS[cfg["features"]]].clone()
    mean = x[fit_mask].mean(0)
    std = x[fit_mask].std(0).clamp(min=1e-6)
    x = (x - mean) / std

    edge_index = data.edge_index
    if cfg.get("undirected", True):
        edge_index = to_undirected(edge_index)

    y = data.y
    y_np, ts_np = y.numpy(), data.time_step.numpy()
    loss_fn = _loss_fn(cfg, y[fit_mask])

    model = build_gnn(cfg, in_dim=x.size(1))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 0.005),
                           weight_decay=cfg.get("weight_decay", 5e-4))

    vm, tm = val_mask.numpy(), test_mask.numpy()
    best_pr, best_state, wait, epoch = -1.0, None, 0, 0
    for epoch in range(1, cfg.get("epochs", 200) + 1):
        model.train()
        opt.zero_grad()
        out = model(x, edge_index)
        loss = loss_fn(out[fit_mask], y[fit_mask])
        loss.backward()
        opt.step()

        probs = _probs(model, x, edge_index)
        val_m = evaluate_binary(y_np[vm], probs[vm])
        if epoch % 10 == 0 or epoch == 1:
            log.info("epoch %03d | loss %.4f | val PR-AUC %.4f | val F1 %.4f",
                     epoch, loss.item(), val_m["pr_auc"], val_m["f1"])

        if val_m["pr_auc"] > best_pr:
            best_pr, best_state, wait = val_m["pr_auc"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.get("patience", 30):
                log.info("Early stopping at epoch %d (best val PR-AUC %.4f)", epoch, best_pr)
                break

    model.load_state_dict(best_state)
    probs = _probs(model, x, edge_index)
    np.save(RESULTS / f"{name}_probs.npy", probs)

    thr = _best_threshold(y_np[vm], probs[vm])  # chosen on validation only
    result = {
        "name": name,
        "group": cfg.get("group", name),
        "model": cfg["model"],
        "features": cfg["features"],
        "seed": cfg.get("seed", 42),
        "epochs_run": epoch,
        "val_pr_auc": round(best_pr, 4),
        "threshold": thr,
        "test_at_0.5": {k: round(v, 4) for k, v in evaluate_binary(y_np[tm], probs[tm], 0.5).items()},
        "test_at_val_thr": {k: round(v, 4) for k, v in evaluate_binary(y_np[tm], probs[tm], thr).items()},
        "regimes": _regimes(y_np, probs, tm, ts_np, 0.5),
        "regimes_val_thr": _regimes(y_np, probs, tm, ts_np, thr),
        "config": cfg,
    }
    log.info("RESULT %s: %s", name, {k: result[k] for k in ("test_at_0.5", "regimes")})

    torch.save({"state_dict": best_state, "config": cfg, "mean": mean, "std": std},
               ckpt_dir / f"{name}_best.pt")
    with open(RESULTS / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    return result