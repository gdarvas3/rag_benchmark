"""Streamlit dashboard: results, per-question drill-down, live demo.

Run with ``ragbench dashboard`` (or ``streamlit run src/ragbench/dashboard/app.py``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ragbench.config import VARIANTS
from ragbench.dashboard.data import (
    list_runs,
    load_comparisons,
    load_output,
    load_question_table,
    load_summary,
)

# Fixed categorical order: a variant keeps its color in every chart and filter state.
VARIANT_COLORS = dict(zip(VARIANTS, [
    "#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
]))
STAGE_COLORS = {"retrieve": "#2a78d6", "rerank": "#eb6834", "generate": "#1baf7a",
                "agent_overhead": "#eda100"}
HEADLINE_METRICS = ["f1", "em", "recall@5", "mrr", "ndcg@5", "faithfulness",
                    "answer_relevancy", "context_precision", "total_s", "llm_s", "llm_calls"]

st.set_page_config(page_title="RAG Benchmark", layout="wide")
RESULTS_DIR = Path(os.environ.get("RAGBENCH_RESULTS_DIR", "results"))


def _layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=title, height=height, margin={"l": 10, "r": 10, "t": 50, "b": 10},
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        yaxis={"gridcolor": "rgba(128,128,128,0.15)", "zeroline": False},
        xaxis={"showgrid": False}, bargap=0.35, hovermode="closest",
    )
    return fig


def metric_chart(df: pd.DataFrame, metric: str, variants: list[str]) -> go.Figure:
    d = df[df.metric == metric].set_index("variant").reindex(variants).dropna(subset=["mean"])
    fig = go.Figure(go.Bar(
        x=d.index, y=d["mean"],
        marker={"color": [VARIANT_COLORS.get(v, "#888") for v in d.index],
                    "cornerradius": 4, "line": {"width": 0}},
        error_y={"type": "data", "symmetric": False, "array": d["hi"] - d["mean"],
                     "arrayminus": d["mean"] - d["lo"], "color": "rgba(128,128,128,0.8)",
                     "thickness": 1.5, "width": 4},
        customdata=d[["lo", "hi", "n"]].values,
        hovertemplate="%{x}<br>mean %{y:.3f}<br>95% CI %{customdata[0]:.3f}–%{customdata[1]:.3f}"
                      "<br>n = %{customdata[2]}<extra></extra>",
    ))
    return _layout(fig, metric)


def latency_chart(table: pd.DataFrame, run, variants: list[str]) -> go.Figure:
    rows = []
    for v in variants:
        outs = [load_output(run, v, q) for q in table[table.variant == v].qid]
        if outs:
            rows.append({"variant": v, **{s: sum(o.timings.get(s, 0.0) for o in outs) / len(outs)
                                          for s in STAGE_COLORS}})
    d = pd.DataFrame(rows).set_index("variant")
    fig = go.Figure([
        go.Bar(name=s, x=d.index, y=d[s], marker={"color": c, "line": {"width": 2, "color": "white"}},
               hovertemplate=f"%{{x}}<br>{s}: %{{y:.2f}} s<extra></extra>")
        for s, c in STAGE_COLORS.items() if d[s].sum() > 0
    ])
    fig.update_layout(barmode="stack", legend={"orientation": "h", "y": 1.12})
    return _layout(fig, "Mean latency per question by stage (s)", 380)


def page_results(run, table: pd.DataFrame) -> None:
    summary = load_summary(run)
    variants = [v for v in VARIANTS if v in run.variants]
    qtypes = sorted(t for t in table.qtype.unique() if t) if not table.empty else []
    c1, c2 = st.columns([3, 1])
    chosen = c1.multiselect("Variants", variants, default=variants)
    qtype = c2.selectbox("Question type", ["all", *qtypes])
    if qtype != "all":  # recompute means on the filtered questions (no CIs)
        sub = table[table.qtype == qtype]
        num = sub.drop(columns=["qid", "question", "qtype", "gold", "answer"]).groupby("variant")
        means = num.mean(numeric_only=True)
        summary = means.reset_index().melt(id_vars="variant", var_name="metric",
                                           value_name="mean")
        summary["lo"] = summary["hi"] = summary["mean"]
        summary["n"] = sub.groupby("variant").size().reindex(summary.variant).values

    present = [m for m in HEADLINE_METRICS if m in set(summary.metric)]
    pivot = summary[summary.metric.isin(present)].pivot(index="variant", columns="metric",
                                                         values="mean")
    st.dataframe(pivot.reindex([v for v in chosen if v in pivot.index])[present]
                 .style.format("{:.3f}"), width="stretch")
    cols = st.columns(2)
    for i, m in enumerate(present):
        cols[i % 2].plotly_chart(metric_chart(summary, m, chosen), width="stretch")
    st.plotly_chart(latency_chart(table, run, chosen), width="stretch")
    comp = load_comparisons(run)
    if not comp.empty:
        st.subheader("Paired comparisons (bootstrap)")
        st.dataframe(comp, width="stretch")


def page_drilldown(run, table: pd.DataFrame) -> None:
    if table.empty:
        st.info("No outputs in this run.")
        return
    flt = st.radio("Show", ["all", "variants disagree", "all wrong"], horizontal=True)
    by_q = table.groupby("qid")
    qids = list(by_q.groups)
    if "f1" in table and flt == "variants disagree":
        qids = [q for q in qids if by_q.get_group(q).f1.nunique() > 1]
    elif "f1" in table and flt == "all wrong":
        qids = [q for q in qids if by_q.get_group(q).f1.max() == 0]
    if not qids:
        st.info("No question matches this filter.")
        return
    labels = {q: f"{q} — {by_q.get_group(q).question.iloc[0][:90]}" for q in qids}
    qid = st.selectbox("Question", qids, format_func=labels.get)
    rows = by_q.get_group(qid)
    first = rows.iloc[0]
    st.markdown(f"**Question:** {first.question}  \n**Gold answer:** {first.gold}  \n"
                f"**Type:** {first.qtype}")
    from ragbench.dashboard.data import load_questions

    q = load_questions(run).get(qid)
    gold_docs = set(q.gold_doc_ids) if q else set()
    variants = [v for v in VARIANTS if v in set(rows.variant)]
    for col, v in zip(st.columns(min(len(variants), 4)) * 2, variants):
        o = load_output(run, v, qid)
        r = rows[rows.variant == v].iloc[0]
        with col.container(border=True):
            st.markdown(f"**{v}**")
            st.markdown(f"Answer: `{o.answer}`")
            metrics = {k: r.get(k) for k in ("f1", "recall@5", "total_s") if k in r}
            st.caption(" · ".join(f"{k} {val:.2f}" for k, val in metrics.items()
                                  if pd.notna(val)))
            with st.expander(f"Candidates ({len(o.candidates)})"):
                for c in o.candidates[:10]:
                    mark = "✅ " if c.chunk.doc_id in gold_docs else ""
                    st.markdown(f"{mark}`{c.chunk.doc_id or 'KG'}` ({c.score:.3f}) "
                                f"{c.chunk.text[:160]}")
            with st.expander(f"Context ({o.context_tokens} tokens)"):
                for c in o.context:
                    st.markdown(f"`{c.chunk.doc_id or 'KG'}` {c.chunk.text[:300]}")
            st.caption(" · ".join(f"{k} {t:.2f}s" for k, t in o.timings.items()))
            if o.trace:
                with st.expander("Agent trace"):
                    for step in o.trace:
                        st.markdown(f"**{step['node']}** ({step['seconds']:.2f}s): "
                                    f"`{step['input']}` → `{step['output']}`")


@st.cache_resource
def _demo_resources(config_path: str):
    from ragbench.config import load_config
    from ragbench.resources import Resources

    cfg = load_config(Path(config_path))
    return cfg, Resources.from_config(cfg)


def page_demo() -> None:
    configs = sorted(str(p) for p in Path("configs").glob("*.yaml"))
    if not configs:
        st.info("No configs found in ./configs.")
        return
    config_path = st.selectbox("Config", configs)
    cfg, res = _demo_resources(config_path)
    has_graph = (cfg.index_dir / "graph" / "ragbench_build.json").exists()
    options = [v for v in VARIANTS if has_graph or not (v.startswith("graph") or v == "agentic")]
    if not has_graph:
        st.caption("No graph index for this config: graph and agentic variants are hidden.")
    chosen = st.multiselect("Variants", options, default=[v for v in ("closed_book", "dense",
                                                                     "hybrid_rerank")
                                                          if v in options])
    question = st.text_input("Question")
    if not (question and chosen and st.button("Ask")):
        return
    from ragbench.pipelines.registry import build_pipeline
    from ragbench.types import Question

    q = Question("demo", question, [], [], "demo")
    for col, v in zip(st.columns(min(len(chosen), 4)) * 2, chosen):
        with col.container(border=True), st.spinner(v):
            o = build_pipeline(v, res, cfg).answer(q)
            st.markdown(f"**{v}**")
            st.markdown(o.answer)
            st.caption(f"{o.timings['total']:.2f}s · {o.llm_calls} LLM calls")
            for c in o.context[:5]:
                st.caption(f"`{c.chunk.doc_id or 'KG'}` {c.chunk.text[:160]}")


def main() -> None:
    st.sidebar.title("RAG Benchmark")
    page = st.sidebar.radio("Page", ["Results", "Drill-down", "Live demo"])
    if page == "Live demo":
        page_demo()
        return
    runs = list_runs(RESULTS_DIR)
    if not runs:
        st.info(f"No runs found in {RESULTS_DIR.resolve()}.")
        return
    run = st.sidebar.selectbox(
        "Run", runs, format_func=lambda r: f"{r.name} ({r.generator_model})"
    )
    if not run.evaluated:
        st.warning(f"Run not evaluated yet: `ragbench evaluate {run.path}`")
        return
    table = load_question_table(run)
    if page == "Results":
        page_results(run, table)
    else:
        page_drilldown(run, table)


main()
