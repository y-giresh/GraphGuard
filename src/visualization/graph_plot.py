"""Interactive PyVis graph: node color = model risk, edge style = explanation score."""
import numpy as np
from pyvis.network import Network

UP, DOWN, NEUTRAL = "#8250df", "#0969da", "#bbbbbb"  # purple: raises risk, blue: lowers it


def risk_color(p):
    if p < 0.3:
        return "#2ea043"   # green
    if p < 0.7:
        return "#f0883e"   # orange
    return "#da3633"       # red


def _pairs(r):
    """One signed score per undirected edge (both directions carry the same value)."""
    ei = r["edge_index"].numpy()
    score = r["edge_mask"].numpy().astype(float)
    und = {}
    for (u, v), s in zip(ei.T, score):
        key = (int(min(u, v)), int(max(u, v)))
        if key not in und or abs(s) > abs(und[key]):
            und[key] = float(s)
    return und


def build_graph_html(r):
    method = r.get("method", "gnnexplainer")
    risk = np.asarray(r["node_risk"])
    subset = r["subset"].numpy()
    center = int(r["center"])

    net = Network(height="520px", width="100%", bgcolor="#ffffff",
                  font_color="#222222", cdn_resources="in_line")
    for i in range(len(subset)):
        is_c = i == center
        net.add_node(
            int(i), label=str(int(subset[i])),
            title=f"node {int(subset[i])} | model risk {risk[i]:.2f}",
            color=risk_color(float(risk[i])),
            size=32 if is_c else 16, borderWidth=4 if is_c else 1,
        )

    und = _pairs(r)
    scale = max((abs(s) for s in und.values()), default=0.0) + 1e-9
    for (u, v), s in und.items():
        w = abs(s) / scale
        if method == "occlusion":
            if abs(s) < 0.005:
                color, title = NEUTRAL, "removing this edge changes the risk by less than 0.5 points"
            elif s > 0:
                color, title = UP, f"removing this edge lowers the risk by {s:.2f}"
            else:
                color, title = DOWN, f"removing this edge raises the risk by {-s:.2f}"
        else:
            color = NEUTRAL if w < 0.5 else "#222222"
            title = f"GNNExplainer mask {w:.2f} (illustrative)"
        net.add_edge(u, v, width=1 + 8 * w, title=title, color=color)

    net.toggle_physics(True)
    return net.generate_html()


def explanation_text(r):
    method = r.get("method", "gnnexplainer")
    risk = np.asarray(r["node_risk"])
    subset = r["subset"].numpy()
    c = int(r["center"])

    others = [i for i in range(len(subset)) if i != c]
    if not others:
        return "This transaction has no neighbors in the graph, so the prediction rests on its own features."
    high = sum(risk[i] > 0.5 for i in others)
    text = f"{high} of {len(others)} other nodes in the 2-hop neighborhood have model risk above 0.5."

    und = _pairs(r)
    if und and method == "occlusion":
        (u, v), s = max(und.items(), key=lambda kv: abs(kv[1]))
        if abs(s) >= 0.005:
            direction = "lowers" if s > 0 else "raises"
            text += (f" Removing the edge between nodes {int(subset[u])} and {int(subset[v])} "
                     f"{direction} this transaction's risk by {abs(s):.2f}, the largest single-edge effect.")
        else:
            text += " No single edge changes this transaction's risk by more than 0.5 points."
        text += " Each edge is tested alone, so combined effects are not captured."
    elif und:
        text += " GNNExplainer's edge masks were unstable in our evaluation, so they are illustrative only."
    return text