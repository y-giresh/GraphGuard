import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv


class GNN(nn.Module):
    """Configurable GCN / GraphSAGE / GAT node classifier."""

    def __init__(self, kind, in_dim, hidden=128, num_layers=2, dropout=0.3, heads=4, num_classes=2):
        super().__init__()
        kind = kind.lower()
        if kind not in {"gcn", "graphsage", "gat"}:
            raise ValueError(f"Unknown model kind: {kind}")
        self.kind, self.dropout = kind, dropout

        self.convs = nn.ModuleList()
        dim = in_dim
        for _ in range(num_layers):
            if kind == "gcn":
                self.convs.append(GCNConv(dim, hidden))
            elif kind == "graphsage":
                self.convs.append(SAGEConv(dim, hidden))
            else:  # gat: concatenated heads give `hidden` total dims
                self.convs.append(GATConv(dim, hidden // heads, heads=heads, dropout=dropout))
            dim = hidden
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index, return_embedding=False):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        if return_embedding:
            return x
        return self.head(x)


def build_gnn(cfg, in_dim):
    return GNN(
        kind=cfg["model"],
        in_dim=in_dim,
        hidden=cfg.get("hidden", 128),
        num_layers=cfg.get("num_layers", 2),
        dropout=cfg.get("dropout", 0.3),
        heads=cfg.get("heads", 4),
    )