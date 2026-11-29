"""Load Elliptic and build a temporal train/test split with unlabeled nodes masked out."""
from pathlib import Path
import pandas as pd
import torch
from torch_geometric.datasets import EllipticBitcoinDataset

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"

# Elliptic has 49 time steps. Train on 1-34, test on 35-49.
TRAIN_LAST_STEP = 34

# In PyG: y = 0 (licit), 1 (illicit), 2 (unknown)
UNKNOWN_LABEL = 2


def _find_features_csv(root):
    matches = list(Path(root).rglob("elliptic_txs_features.csv"))
    if not matches:
        raise FileNotFoundError(
            f"elliptic_txs_features.csv not found under {root}. "
            "Run scripts/download_dataset.py first."
        )
    return matches[0]


def load_elliptic(root=ROOT):
    """Return the PyG Data object with train_mask, test_mask, and a time_step tensor."""
    dataset = EllipticBitcoinDataset(root=str(root))
    data = dataset[0]

    # Raw CSV: column 0 = transaction id, column 1 = time step (1..49).
    # Rows are in the same order PyG used to build the nodes.
    feats = pd.read_csv(_find_features_csv(root), header=None, usecols=[1])
    time_step = torch.tensor(feats[1].values, dtype=torch.long)
    assert len(time_step) == data.num_nodes, "time step / node count mismatch"
    data.time_step = time_step

    labeled = data.y != UNKNOWN_LABEL
    data.train_mask = labeled & (time_step <= TRAIN_LAST_STEP)
    data.test_mask = labeled & (time_step > TRAIN_LAST_STEP)
    return data


if __name__ == "__main__":
    data = load_elliptic()
    print("Total nodes:        ", data.num_nodes)
    print("Time steps:         ", int(data.time_step.min()), "to", int(data.time_step.max()))
    print("Labeled train nodes:", int(data.train_mask.sum()))
    print("Labeled test nodes: ", int(data.test_mask.sum()))
    print("Illicit in train:   ", int((data.y[data.train_mask] == 1).sum()))
    print("Illicit in test:    ", int((data.y[data.test_mask] == 1).sum()))