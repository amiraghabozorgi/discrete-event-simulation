"""Explore saved replications, class outcomes and load sensitivity."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

results = Path(__file__).resolve().parents[1] / "results"
st.set_page_config(page_title="Queue policies", layout="wide")
st.title("How routing changes response time")
if not (results / "run.json").exists():
    st.info("Run python -m src.main to create the study results.")
    st.stop()
cfg = json.loads((results / "run.json").read_text(encoding="utf-8"))["settings"]
model = cfg["model"]
reps = cfg["experiment"]["replications"]
st.caption(
    f"{model['servers']} servers · {model['target_rho']:.0%} offered load · {reps} matched replications"
)
stats = pd.read_csv(results / "statistics.csv").set_index("policy")
rep = pd.read_csv(results / "replication_metrics.csv")
sweep = pd.read_csv(results / "sensitivity.csv")
names = {
    "A": "Pooled FCFS",
    "B": "Separate lines",
    "C": "Shortest line",
    "D": "Priority",
}
policy = st.selectbox("Routing policy", list(names), format_func=names.get)
r = stats.loc[policy]
a, b, c = st.columns(3)
a.metric("Mean response", f"{r.mean_response:.3f}")
b.metric("99th percentile", f"{r.p99:.2f}")
c.metric(f"Over {model['sla_threshold']:g} units", f"{r.violation:.2%}")
st.caption(
    f"95% interval for the mean response [{r.mean_response - r.mean_response_hw:.3f}, {r.mean_response + r.mean_response_hw:.3f}]"
)
if policy == "D":
    st.subheader("Priority classes")
    st.dataframe(
        pd.read_csv(results / "priority.csv")[
            ["priority", "mean_response", "p95", "p99", "violation"]
        ],
        hide_index=True,
    )
st.subheader("Mean response by replication")
st.line_chart(
    rep.pivot(index="rep", columns="policy", values="mean_response")[
        list(dict.fromkeys(["A", policy]))
    ]
)
st.subheader("Load sensitivity")
servers = st.select_slider("Servers", options=sorted(sweep.servers.unique().tolist()))
st.line_chart(
    sweep[sweep.servers == servers].pivot(
        index="rho", columns="policy", values="mean_response"
    )
)
st.caption(
    "A shares one line. B uses separate lines. Each curve holds aggregate speed fixed across server counts at a given load."
)
with st.expander("Replication data"):
    st.dataframe(rep[rep.policy == policy], hide_index=True)
