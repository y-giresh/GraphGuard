"""Load Elliptic and build a temporal train/test split with unlabeled nodes masked out."""
from pathlib import Path
import torch
from torch_geometric.datasets import EllipticBitcoinDataset

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"

# Elliptic has 49 time steps. Train on 1-34, test on 35-49.
TRAIN_LAST_STEP = 34

# In PyG: y = 0 (licit), 1 (illicit), 2 (unknown)
UNKNOWN_LABEL = 2


def load_elliptic(root=ROOT):
    """Return the PyG Data object with train_mask, test_mask, and a time_step tensor."""
    dataset = EllipticBitcoinDataset(root=str(root))
    data = dataset[0]

    # PyG stores the time step as the first feature column (values 1..49).
    time_step = data.x[:, 0].long()
    data.time_step = time_step

    labeled = data.y != UNKNOWN_LABEL
    data.train_mask = labeled & (time_step <= TRAIN_LAST_STEP)
    data.test_mask = labeled & (time_step > TRAIN_LAST_STEP)
    return data


if __name__ == "__main__":
    data = load_elliptic()
    print("Total nodes:        ", data.num_nodes)
    print("Labeled train nodes:", int(data.train_mask.sum()))
    print("Labeled test nodes: ", int(data.test_mask.sum()))
    print("Illicit in train:   ", int((data.y[data.train_mask] == 1).sum()))
    print("Illicit in test:    ", int((data.y[data.test_mask] == 1).sum()))