import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.inference.predictor import (available_models, compare_models, explain,
                                     find_demo_nodes, get_data)
from src.visualization.graph_plot import build_graph_html, explanation_text

st.set_page_config(page_title="GraphGuard", layout="wide")
st.title("GraphGuard")
st.caption("Explainable fraud detection on the Elliptic Bitcoin transaction graph. "
           "Research demo on anonymized public data, not a production system.")

models = available_models()
if not models:
    st.error("No trained models found in outputs/checkpoints/. Train one first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    default = models.index("graphsage_local93") if "graphsage_local93" in models else 0
    model = st.selectbox("Model", models, index=default)
    step_lo, step_hi = st.slider("Time steps (test period)", 35, 49, (35, 42))
    size_lo, size_hi = st.slider("Neighborhood size (nodes)", 3, 60, (8, 40))
    mode = st.radio("Pick transaction", ["From riskiest list", "Enter node index"])

    node_idx = None
    if mode == "From riskiest list":
        with st.spinner("Searching transactions..."):
            cands = find_demo_nodes(model, step_lo, step_hi, size_lo, size_hi)
        if not cands:
            st.warning("No transactions match. Widen the ranges.")
        else:
            pick = st.selectbox(
                "Transaction", cands,
                format_func=lambda c: f"node {c['node_idx']} | step {c['time_step']} | "
                                      f"risk {c['risk']:.2f} | {c['size']} nodes")
            node_idx = pick["node_idx"]
    else:
        node_idx = int(st.number_input("Node index", 0, get_data().num_nodes - 1, 0))
    go = st.button("Analyze", type="primary", disabled=node_idx is None)

if go and node_idx is not None:
    data = get_data()
    with st.spinner("Running GNNExplainer..."):
        r = explain(model, node_idx)
    truth = {0: "licit", 1: "illicit", 2: "unlabeled"}[int(data.y[node_idx])]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted risk", f"{r['risk']:.1%}")
    c2.metric("Flagged (threshold 0.5)", "Illicit" if r["risk"] >= 0.5 else "Licit")
    c3.metric("Ground truth", truth)
    c4.metric("Time step", int(data.time_step[node_idx]))

    st.subheader("Neighborhood graph")
    st.caption("Node color = model risk (green < 0.3, orange < 0.7, red above). "
               "Thick dark edges = most important to the explanation. Large outlined node = selected transaction.")
    components.html(build_graph_html(r), height=540, scrolling=False)
    st.info(explanation_text(r))

    left, right = st.columns(2)
    with left:
        st.subheader("Top features")
        st.caption("Anonymized: names are column indices, not real meanings.")
        feats = pd.DataFrame(r["top_features"], columns=["feature", "importance"]).set_index("feature")
        st.bar_chart(feats)
    with right:
        st.subheader("Model comparison (same transaction)")
        comp = pd.DataFrame(compare_models(node_idx).items(), columns=["model", "illicit risk"])
        st.dataframe(comp.style.format({"illicit risk": "{:.1%}"}), hide_index=True)
else:
    st.write("Choose a transaction in the sidebar and click **Analyze**.")