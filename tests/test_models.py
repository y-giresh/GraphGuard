import pytest
import torch
from src.models.gnn import build_gnn


@pytest.mark.parametrize("kind", ["gcn", "graphsage", "gat"])
def test_forward_shape(kind):
    x = torch.randn(10, 93)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    model = build_gnn({"model": kind, "hidden": 32, "heads": 4}, in_dim=93)
    assert model(x, edge_index).shape == (10, 2)