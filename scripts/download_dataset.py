"""Download the Elliptic Bitcoin dataset via PyTorch Geometric."""
from pathlib import Path
from torch_geometric.datasets import EllipticBitcoinDataset

ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    dataset = EllipticBitcoinDataset(root=str(ROOT))
    data = dataset[0]
    print(f"Nodes:    {data.num_nodes}")
    print(f"Edges:    {data.num_edges}")
    print(f"Features: {data.num_node_features}")
    print(f"Classes:  {dataset.num_classes}")


if __name__ == "__main__":
    main()