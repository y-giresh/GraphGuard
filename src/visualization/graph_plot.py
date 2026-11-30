"""Interactive PyVis graph: node color = model risk, edge width = explainer importance."""
import numpy as np
from pyvis.network import Network


def risk_color(p):
    if p < 0.3:
        return "#2ea043"   # green
    if p < 0.7:
        return "#f0883e"   # orange
    return "#da3633"       # red


def build_graph_html(r):
    ei = r["edge_index"].numpy()
    mask = r["edge_mask"].numpy()
    mask = mask / (mask.max() + 1e-9)
    risk = np.asarray(r["node_risk"])
    subset = r["subset"].numpy()
    center = int(r["center"])

    net = Network(height="520px", width="100%", bgcolor="#ffffff",
                  font_color="#222222", cdn_resources="in_line")
    for i in range(len(subset)):
        is_c = i == center
        net.add_node(
            int(i),
            label=str(int(subset[i])),
            title=f"node {int(subset[i])} | model risk {risk[i]:.2f}",
            color=risk_color(float(risk[i])),
            size=32 if is_c else 16,
            borderWidth=4 if is_c else 1,
        )

    # collapse the two directions of each edge into one, keeping the larger weight
    und = {}
    for (u, v), w in zip(ei.T, mask):
        key = (int(min(u, v)), int(max(u, v)))
        und[key] = max(und.get(key, 0.0), float(w))
    for (u, v), w in und.items():
        net.add_edge(u, v, width=1 + 8 * w, title=f"importance {w:.2f}",
                     color="#888888" if w < 0.5 else "#222222")

    net.toggle_physics(True)
    return net.generate_html()


def explanation_text(r):
    ei = r["edge_index"].numpy()
    mask = r["edge_mask"].numpy()
    risk = np.asarray(r["node_risk"])
    subset = r["subset"].numpy()
    c = int(r["center"])

    others = [i for i in range(len(subset)) if i != c]
    high = sum(risk[i] > 0.5 for i in others)
    text = f"{high} of {len(others)} other nodes in the 2-hop neighborhood have model risk above 0.5."

    touching = (ei[0] == c) | (ei[1] == c)
    if touching.any():
        idx = int(np.argmax(np.where(touching, mask, -1)))
        other = int(ei[1][idx] if ei[0][idx] == c else ei[0][idx])
        text += (f" Among the edges touching this transaction, the explainer weighted most the one "
                 f"to node {int(subset[other])} (model risk {risk[other]:.2f}).")
    return text + " This shows what the model relied on, not proof of why fraud occurred."