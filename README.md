# GraphGuard

**Explainable fraud detection on the Elliptic Bitcoin transaction graph, with honest evaluation under temporal drift.**

GraphGuard is an end-to-end ML project: data pipeline, baselines, Graph Neural Networks (GCN, GraphSAGE, GAT), a leakage-free hybrid model, a study of concept drift, an evaluation of explanation methods, and an interactive web app.

> **Status: work in progress.** Modelling, drift and explainability studies are complete. A second dataset, a REST API, Docker, CI and public deployment are still planned (see [Roadmap](#roadmap)).

---

## Key findings

All numbers are on the held-out **temporal test set** (time steps 35 to 49), illicit-class metrics, threshold 0.5, **mean ± std over 3 seeds** unless stated.

1. **A tuned XGBoost matches or beats every graph model I tested.** On the same 93 local features, XGBoost reaches F1 0.744 vs 0.630 for the best GNN (GraphSAGE). A leakage-free stacked hybrid (XGBoost + out-of-fold GraphSAGE score) ties XGBoost (0.737 vs 0.744, within noise) but does not beat it.
2. **The loss function matters more than architecture or regularization.** For GraphSAGE, switching from class-weighted cross-entropy to plain cross-entropy or focal loss raised F1 from 0.450 to about 0.63. Dropout and weight-decay sweeps stayed within a few F1 points.
3. **Every static model collapses after time step 43.** Post-43 F1 is 0.01 to 0.04 for all model families. The cause is a regime change in the data, not a weakness of one model.
4. **The collapse is partly recoverable by retraining on recent labels, but the benefit shrinks fast as labels get delayed.** See the drift study below.
5. **GNNExplainer was unstable in my evaluation, so the app defaults to a deterministic occlusion explanation.** See the explainability study below.

---

## Dataset

[Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), loaded through PyTorch Geometric.

| Item | Value |
|---|---|
| Transactions (nodes) | 203,769 |
| Edges | 234,355 |
| Features | 165 (anonymized): 93 local + 72 neighbor-aggregated |
| Time steps | 49 |
| Labeled train (steps 1-34) | 29,894 nodes, 3,462 illicit |
| Labeled test (steps 35-49) | 16,670 nodes, 1,083 illicit |

Design choices that keep the evaluation honest:

- **Temporal split, not random.** Train on steps 1-34, test on 35-49.
- **Unlabeled nodes are masked** out of the loss and every metric.
- **Validation inside the training period.** GNNs hold out steps 30-34 for early stopping and threshold selection. The test set is never used for any choice.
- **Feature scaling is fit on training nodes only.**
- **Two feature sets:** `local93` (per-transaction features only) and `all165` (also includes neighbor aggregates that already contain graph information).
- A unit test caught and fixed an early bug where the time step was read from the wrong column, which had put almost every node in the training set.

---

## Results

### Model comparison

| Model | Features | F1 | PR-AUC | pre-43 F1 | post-43 F1 |
|---|---|---|---|---|---|
| XGBoost | all165 | **0.794 ± 0.004** | **0.799 ± 0.002** | 0.897 | 0.031 |
| XGBoost | local93 | 0.744 ± 0.010 | 0.786 ± 0.001 | 0.854 | 0.036 |
| Hybrid: XGBoost + out-of-fold GraphSAGE score | local93 | 0.737 ± 0.007 | 0.788 ± 0.003 | 0.850 | 0.023 |
| Hybrid with in-sample GNN embeddings (leaky) | local93 | 0.686 ± 0.027 | 0.760 ± 0.018 | 0.813 | 0.021 |
| GraphSAGE (CE loss) | local93 | 0.630 ± 0.026 | 0.653 ± 0.013 | 0.739 | 0.013 |
| GraphSAGE (CE loss) | all165 | 0.604 ± 0.025 | 0.609 ± 0.028 | 0.676 | 0.012 |
| GAT (CE loss) | local93 | 0.593 ± 0.035 | 0.621 ± 0.013 | 0.693 | 0.012 |
| GAT (CE loss) | all165 | 0.414 ± 0.061 | 0.440 ± 0.091 | 0.467 | 0.000 |
| GCN (CE loss) | all165 | 0.181 ± 0.314 | 0.455 ± 0.116 | 0.204 | 0.000 |
| GCN (CE loss) | local93 | 0.079 ± 0.137 | 0.414 ± 0.069 | 0.092 | 0.000 |

Notes:

- GCN is unstable under CE loss: its std exceeds its mean, meaning some seeds predicted almost nothing as illicit at threshold 0.5. I treat it as "unstable in this setup", not as a ranking.
- The leaky hybrid shows that feeding XGBoost GNN outputs computed on nodes the GNN was trained on silently hurts. The out-of-fold version fixes it.
- A hypothesis (not tested): the `all165` aggregates already carry what message passing would add, which is why local-feature XGBoost is so competitive.

### Loss function (GraphSAGE, local93)

| Loss | F1 | PR-AUC |
|---|---|---|
| Weighted cross-entropy | 0.450 ± 0.015 | 0.561 ± 0.044 |
| Cross-entropy | 0.630 ± 0.026 | 0.653 ± 0.013 |
| Focal | 0.633 ± 0.006 | 0.656 ± 0.004 |

### Failure analysis: the step-43 collapse

![Per-time-step F1](docs/images/per_timestep_f1.png)

Both XGBoost and GraphSAGE drop to near-zero F1 from step 43 onward. This is commonly attributed to a dark-market shutdown around that step, but I have not verified that against the dataset paper, so treat the cause as unconfirmed. What I did measure: a static model's post-43 ROC-AUC is only about 0.63, while models retrained on recent data reach about 0.95. The features still separate the classes, but the old decision boundary no longer fits.

### Drift study: rolling retraining

For each test step *t*, XGBoost (local93) is retrained on labeled data from a recent window, assuming labels up to step *t − delay* are known.

![Rolling retraining](docs/images/rolling_retraining.png)

Post-43 F1 (mean of 3 seeds):

| Window | delay 1 | delay 3 | delay 5 |
|---|---|---|---|
| static (no retraining) | 0.036 | 0.036 | 0.036 |
| last 5 steps | **0.603** | 0.183 | 0.109 |
| last 10 steps | 0.552 | **0.262** | **0.229** |
| last 20 steps | 0.481 | not run | not run |
| all history (expanding) | 0.429 | not run | not run |

- With fresh labels, **shorter windows adapt best**, and old pre-shutdown data hurts.
- As the label delay grows, the benefit falls sharply and the **best window flips from 5 to 10 steps**.
- At delay 5, retraining still gives roughly 6x the static post-43 F1, but that is far from a fix.

Limitations: only XGBoost on local93 was tested, window widths were not re-tuned per delay, and real fraud labels may arrive later than 5 steps.

### Explainability study

Edge explanations were evaluated on 40 flagged test transactions (GraphSAGE, CE loss) with a fidelity test (remove or keep the top-ranked edges and measure the change in predicted risk), a seed-stability test, and a model-randomization check.

| Finding | Result |
|---|---|
| GNNExplainer stability across two seeds | Spearman about 0 (unstable) |
| GNNExplainer vs occlusion agreement | Spearman 0.059 |
| Keep-only fidelity, lower is better (10% to 50% of edges) | Occlusion -0.056 to -0.063, GNNExplainer 0.076 to -0.021, random 0.091 to 0.046 |
| Occlusion scores, trained vs random-weights model | Spearman 0.09 (depends on the trained model) |

**Occlusion** removes each edge and records how the transaction's risk changes. It is deterministic and has a plain meaning, so the app uses it by default. GNNExplainer remains available and is labeled illustrative.

Limitations: one model, 40 nodes, one edge removed at a time (combined effects are missed), and occlusion's "remove important edges" score is partly circular, so I rely on the keep-only test. An earlier version of this check wrongly reported a model-randomization failure because the trained and random models shared an explainer seed. That was a test bug and has been corrected.

---

## Web app

A Streamlit app lets you pick a flagged test transaction and see:

- predicted illicit risk, the 0.5 flag, the ground-truth label and the time step
- an interactive neighborhood graph (PyVis), with nodes colored by model risk and edges colored by occlusion effect
- a plain-language sentence naming the most influential edge
- the same transaction's risk from every saved model, including XGBoost

![App screenshot](docs/images/app.png)

The app is a research demo on anonymized public data, not a production system. Feature names are column indices, so feature-level explanations are not human-readable.

---

## Project structure

```
GraphGuard/
├── configs/                 # model configs; configs/experiments/ holds sweep specs
├── data/                    # raw and processed data (gitignored)
├── docs/images/             # figures for this README
├── frontend/app.py          # Streamlit app
├── notebooks/               # EDA
├── outputs/                 # checkpoints (gitignored), figures, result JSON/CSV
├── scripts/                 # train, run experiments, aggregate, evaluate explainers
├── src/
│   ├── data/                # Elliptic loader, temporal split
│   ├── models/              # baselines.py, gnn.py (GCN / GraphSAGE / GAT)
│   ├── training/            # full-batch GNN training loop
│   ├── inference/           # load models, find demo nodes, predict
│   ├── explainability/      # GNNExplainer and occlusion
│   ├── visualization/       # per-time-step plot, PyVis graph
│   └── utils/               # metrics, logging, seeding
└── tests/                   # dataset, metrics, model-shape tests
```

---

## Getting started

Requires Python 3.10 to 3.12. The experiments here ran on CPU.

```bash
git clone https://github.com/y-giresh/GraphGuard.git
cd GraphGuard
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    Linux/macOS: source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/download_dataset.py
python -m pytest tests -v
```

Run from the repository root; use `python -m ...` so the `src` imports resolve.

### Reproduce the experiments

```bash
python -m scripts.train_baselines                                   # LogReg + XGBoost
python -m scripts.run_xgboost_seeds                                 # XGBoost, 3 seeds
python -m scripts.run_experiments configs/experiments/e04_models_ce.yaml   # GNN comparison
python -m scripts.run_hybrid_oof                                    # leakage-free hybrid
python -m scripts.run_rolling 1                                     # rolling retraining (also 3, 5)
python -m scripts.aggregate_results                                 # mean ± std table
python -m scripts.eval_explainer_v2                                 # explainer evaluation
```

Experiment runs are resumable: finished runs are skipped. Logs go to `logs/train.log`.

### Launch the app

```bash
python -m streamlit run frontend/app.py
```

The app lists checkpoints from `outputs/checkpoints/`. Copy a trained checkpoint there (for example a CE-loss GraphSAGE from `outputs/checkpoints/experiments/`) to use it.

---

## Limitations

- Results come from a single dataset. Whether the conclusions generalize is untested (see Roadmap).
- Per-step and post-43 numbers are noisy because few illicit nodes remain after the shift.
- GNN hyperparameters received limited tuning, so "XGBoost beats GNNs" applies to the settings tried, not to all possible GNNs.
- The rolling-retraining study assumes labels become available with a fixed delay.
- Node IDs shown in the app are row indices in the PyG graph, not original Bitcoin transaction IDs.

---

## Roadmap

- [x] Temporal split, unlabeled masking, tests
- [x] Baselines and GCN / GraphSAGE / GAT with multi-seed evaluation
- [x] Loss and regularization experiments
- [x] Leakage-free hybrid model
- [x] Drift analysis and rolling retraining with label delay
- [x] Explainer evaluation and occlusion explanations
- [x] Streamlit app
- [ ] Second dataset (Amazon or YelpChi) to test generalization
- [ ] FastAPI service (`/predict`, `/explain`)
- [ ] Dockerfile and GitHub Actions CI
- [ ] Public deployment (Hugging Face Spaces)
- [ ] Short technical report

---

## Tech stack

Python, PyTorch, PyTorch Geometric, XGBoost, scikit-learn, pandas, NumPy, Matplotlib, Streamlit, PyVis, pytest.

## Author

**Y. Giresh**, B.Tech CSE, IIIT Manipur. [GitHub](https://github.com/y-giresh) · [LinkedIn](https://linkedin.com/in/y-giresh-895947323)

## License

Add a `LICENSE` file (MIT recommended) and state it here.