"""Model comparison dashboard.

Run from ml-platform/:  streamlit run src/ml_platform/dashboard/app.py
Everything is read from MLflow (training runs, evaluation runs, the registry); nothing here changes production.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # lets `streamlit run` find ml_platform without installation

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ml_platform.config import PROJECT_ROOT, load_parameters  # noqa: E402
from ml_platform.dashboard import data  # noqa: E402
from ml_platform.hierarchy import analysis, report  # noqa: E402
from ml_platform.registry import core  # noqa: E402

st.set_page_config(page_title="Model comparison", layout="wide")
VERDICT_ICON = {"promote": "🟢", "reject": "🔴", "inconclusive": "🟠", "no_change": "⚪"}


# ------------------------------------------------------------------ data access
@st.cache_resource
def get_client(uri: str):
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=uri)


@st.cache_data(ttl=60, show_spinner="Reading training runs from MLflow…")
def cached_training_runs(uri: str, prefix: str):
    return data.training_runs(get_client(uri), prefix)


@st.cache_data(ttl=60, show_spinner="Reading evaluation runs from MLflow…")
def cached_evaluation_runs(uri: str, prefix: str):
    return data.evaluation_runs(get_client(uri), prefix)


@st.cache_data(ttl=600, show_spinner="Loading evaluation from MLflow…")
def cached_system_run(uri: str, run_id: str):
    return data.load_system_run(get_client(uri), run_id)


@st.cache_data(ttl=600)
def cached_comparison(uri: str, run_id: str):
    return data.load_json(get_client(uri), run_id, "reports/comparison.json")


@st.cache_data(ttl=60)
def cached_history(uri: str, run_id: str, key: str):
    return data.metric_history(get_client(uri), run_id, key)


@st.cache_data(ttl=60, show_spinner="Reading the registry…")
def cached_registry(uri: str, params_key: str):
    params = load_parameters(os.environ.get("ML_PLATFORM_ENV") or None)
    client = get_client(uri)
    mlflow_params = {**params["mlflow"], "MLFLOW_TRACKING_URI": uri}
    state = core.status(client, mlflow_params, params["registry"])
    return state, core.list_decisions(client, mlflow_params, 20)


# ------------------------------------------------------------------ chart helpers
def pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.2f}%"


def delta_pts(a, b) -> str | None:
    return None if a is None or b is None or pd.isna(a) or pd.isna(b) else f"{(b - a) * 100:+.2f} pts"


def paired_bars(df: pd.DataFrame, category: str, champion: str, candidate: str, title: str = "") -> alt.Chart:
    long = df.melt(id_vars=[category], value_vars=[champion, candidate], var_name="system", value_name="accuracy")
    long["system"] = long["system"].map({champion: "champion", candidate: "candidate"})
    return alt.Chart(long, title=title).mark_bar().encode(
        x=alt.X(f"{category}:N", sort=None, title=None), y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 1])),
        xOffset="system:N", color=alt.Color("system:N", scale=alt.Scale(domain=["champion", "candidate"], range=["#7b8794", "#2f7ed8"])),
        tooltip=[category, "system", alt.Tooltip("accuracy:Q", format=".3f")]).properties(height=320)


def heatmap(matrix: pd.DataFrame, normalize: bool, title: str) -> alt.Chart:
    shown = matrix.div(matrix.sum(axis=1).replace(0, 1), axis=0) if normalize else matrix
    long = shown.reset_index().melt(id_vars="true", var_name="pred", value_name="value")
    base = alt.Chart(long, title=title).encode(x=alt.X("pred:N", title="predicted", sort=None), y=alt.Y("true:N", title="true", sort=None))
    fmt = ".0%" if normalize else "d"
    return (base.mark_rect().encode(color=alt.Color("value:Q", scale=alt.Scale(scheme="blues"), legend=None)) +
            base.mark_text(fontSize=10).encode(text=alt.Text("value:Q", format=fmt),
                                               color=alt.condition(alt.datum.value > shown.to_numpy().max() * 0.55, alt.value("white"), alt.value("black")))
            ).properties(height=max(220, 26 * len(shown)))


def style_diff(df: pd.DataFrame, columns: list[str]):
    fmt = {c: "{:+.3f}" if "difference" in c else "{:.3f}" for c in df.columns if df[c].dtype.kind == "f"}
    return df.style.format(fmt, na_rep="-").map(lambda v: "color:#c0392b" if isinstance(v, float) and v < 0 else "color:#1f8a4c" if isinstance(v, float) and v > 0 else "",
                                                 subset=[c for c in columns if c in df.columns])


# ------------------------------------------------------------------ sidebar
params = load_parameters(os.environ.get("ML_PLATFORM_ENV") or None)
st.sidebar.title("Model comparison")
default_uri = os.environ.get("MLFLOW_TRACKING_URI") or params["mlflow"].get("MLFLOW_TRACKING_URI") or f"sqlite:///{(PROJECT_ROOT / '.mlflow' / 'mlflow.db')}"
uri = st.sidebar.text_input("MLflow tracking URI", default_uri)
prefix = st.sidebar.text_input("Experiment prefix", params["mlflow"]["experiment_prefix"])
if st.sidebar.button("Refresh from MLflow"):
    st.cache_data.clear()

try:
    training = cached_training_runs(uri, prefix)
    evaluations = cached_evaluation_runs(uri, prefix)
except Exception as exc:
    st.error(f"Cannot read MLflow at {uri}: {exc}")
    st.stop()

from ml_platform.hierarchy.packages import MODEL_KEYS  # noqa: E402

model_choice = st.sidebar.selectbox("Model", ["Whole system (all 12)", *MODEL_KEYS],
                                    help="Filters comparisons to those that changed this model, and training runs to this classifier.")
comparisons = evaluations[evaluations["kind"] == "comparison"] if len(evaluations) else evaluations
if model_choice != "Whole system (all 12)" and len(comparisons):
    comparisons = comparisons[comparisons["changed_models"].str.split(",").map(lambda ms: model_choice in ms)]

eval_versions = sorted(comparisons["evaluation_fingerprint"].dropna().unique()) if len(comparisons) else []
eval_version = st.sidebar.selectbox("Evaluation set version", ["any", *eval_versions], help="Fingerprint of the evaluation examples and labels the comparison ran on.")
if eval_version != "any" and len(comparisons):
    comparisons = comparisons[comparisons["evaluation_fingerprint"] == eval_version]

dataset_versions = sorted(training["dataset_version"].dropna().unique()) if len(training) else []
training_versions = st.sidebar.multiselect("Training dataset version", dataset_versions, default=dataset_versions,
                                           help="`dataset_fingerprint` of the training data; 'legacy' = notebook-era models.")

selected_run = None
if len(comparisons):
    labels = {r.run_id: f"{r.started:%Y-%m-%d %H:%M} · {VERDICT_ICON.get(r.verdict, '')} {r.verdict} · {r.changed_models or 'no change'}" for r in comparisons.itertuples()}
    selected_run = st.sidebar.selectbox("Comparison", list(labels), format_func=labels.get)
else:
    st.sidebar.info("No comparison runs yet. Run `kedro run --pipeline compare_candidate`.")

comparison = cached_comparison(uri, selected_run) if selected_run else None
champion = candidate = None
if comparison:
    champ_id = data.find_system_run(evaluations, comparison["champion_system_id"], comparison["evaluation_fingerprint"])
    cand_id = data.find_system_run(evaluations, comparison["candidate_system_id"], comparison["evaluation_fingerprint"])
    champion = cached_system_run(uri, champ_id) if champ_id else None
    candidate = cached_system_run(uri, cand_id) if cand_id else None
    if champion is None or candidate is None or champion["report"] is None or candidate["report"] is None:
        st.warning("The champion/candidate evaluation runs for this comparison are missing in MLflow; only the statistical results are available.")
        champion = candidate = None

tabs = st.tabs(["Overview", "Experiments", "Tier 1", "Tier 2", "Statistical comparison", "Client analysis", "Error analysis", "Promotion"])


def need_comparison() -> bool:
    if champion is None:
        st.info("Select a comparison with both evaluation runs available (sidebar).")
        return False
    return True


# ------------------------------------------------------------------ Overview
with tabs[0]:
    st.header("Overall hierarchical accuracy")
    if comparison:
        decision = comparison["decision"]
        st.subheader(f"{VERDICT_ICON.get(decision['verdict'], '')} {decision['verdict'].upper()} — candidate `{comparison['candidate_system_id']}` "
                     f"vs champion `{comparison['champion_system_id']}`")
        st.caption(f"Changed models: {', '.join(comparison['changed_models']) or 'none'} · evaluation set `{comparison['evaluation_fingerprint']}` · "
                   f"{comparison['system_e2e']['n']} paired examples · {comparison['system_e2e']['clustered']['n_clusters']} clients")
    if need_comparison():
        c, k = champion["report"]["overall"], candidate["report"]["overall"]
        cols = st.columns(4)
        for col, (key, label) in zip(cols, analysis.OVERALL_METRICS):
            col.metric(label, pct(k.get(key)), delta_pts(c.get(key), k.get(key)), help=f"champion: {pct(c.get(key))}")
        st.dataframe(style_diff(analysis.overall_table(champion["report"], candidate["report"]), ["difference"]), hide_index=True, width="stretch")
        st.write("**Error breakdown** (rows)")
        breakdown = pd.DataFrame({"champion": c["error_breakdown"], "candidate": k["error_breakdown"]}).fillna(0).astype(int)
        st.dataframe(breakdown, width="stretch")
        structure = candidate["structure"] or {}
        for warning in structure.get("warnings", []):
            st.warning(warning)
    elif len(evaluations):
        champions = evaluations[(evaluations["kind"] == "system_evaluation") & (evaluations["role"] == "champion")]
        if len(champions):
            overall = (data.load_json(get_client(uri), champions.iloc[0]["run_id"], "reports/system_report.json") or {}).get("overall", {})
            st.write("Latest champion-only evaluation")
            st.columns(4)[0].metric("End-to-end accuracy", pct(overall.get("e2e_accuracy")))

# ------------------------------------------------------------------ Experiments
with tabs[1]:
    st.header("Experiments")
    runs = training[training["dataset_version"].isin(training_versions)] if len(training) else training
    if model_choice != "Whole system (all 12)" and len(runs):
        runs = runs[runs["model"] == model_choice]
    if runs.empty:
        st.info("No training runs match the filters.")
    else:
        show = runs.drop(columns=["legacy"])
        st.dataframe(show, hide_index=True, width="stretch", column_config={"started": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm")})
        metric = st.selectbox("Compare", ["test_accuracy", "test_macro_f1", "holdout_accuracy", "holdout_macro_f1"])
        chart_df = runs.dropna(subset=[metric]).assign(label=lambda d: d["model"] + " · " + d["started"].dt.strftime("%m-%d %H:%M") + " · " + d["dataset_version"].astype(str).str[:8])
        if len(chart_df):
            st.altair_chart(alt.Chart(chart_df).mark_bar().encode(x=alt.X("label:N", sort="-y", title=None), y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1])),
                                                                  color="model:N", tooltip=["model", "started", "dataset_version", metric]).properties(height=320),
                            width="stretch")
        curves = runs[~runs["legacy"]]
        picked = st.multiselect("Learning curves for runs", curves["run_id"], format_func=lambda r: f"{curves.set_index('run_id').loc[r, 'model']} · {r[:8]}")
        if picked:
            key = st.selectbox("Curve", ["val_loss", "val_accuracy", "val_macro_f1", "train_loss"])
            frames = [cached_history(uri, r, key).assign(run=r[:8]) for r in picked]
            curve = pd.concat(frames)
            if len(curve):
                st.altair_chart(alt.Chart(curve).mark_line(point=True).encode(x="step:Q", y=f"{key}:Q", color="run:N").properties(height=300), width="stretch")

# ------------------------------------------------------------------ Tier 1
with tabs[2]:
    st.header("Tier 1: routing accuracy")
    if need_comparison():
        c, k = champion["report"], candidate["report"]
        cols = st.columns(3)
        cols[0].metric("Tier 1 accuracy", pct(k["overall"]["tier1_accuracy"]), delta_pts(c["overall"]["tier1_accuracy"], k["overall"]["tier1_accuracy"]))
        cols[1].metric("Tier 1 macro F1", pct(k["tier1"]["macro_f1"]), delta_pts(c["tier1"]["macro_f1"], k["tier1"]["macro_f1"]))
        cols[2].metric("Misrouted rows", k["overall"]["error_breakdown"].get("tier1_error", 0), k["overall"]["error_breakdown"].get("tier1_error", 0) - c["overall"]["error_breakdown"].get("tier1_error", 0), delta_color="inverse")
        table = analysis.tier1_class_table(c, k)
        st.altair_chart(paired_bars(table, "class", "champion_f1", "candidate_f1", "F1 by Tier-1 category"), width="stretch")
        st.dataframe(style_diff(table, ["f1_difference", "recall_difference", "precision_difference"]), hide_index=True, width="stretch")
        normalize = st.toggle("Normalize rows (recall)", value=True, key="t1norm")
        left, right = st.columns(2)
        for col, system, name in ((left, champion, "Champion"), (right, candidate, "Candidate")):
            matrix = analysis.confusion_matrix(system["confusion"], "tier1", "tier1")
            col.altair_chart(heatmap(matrix, normalize, f"{name}: Tier-1 confusion"), width="stretch")

# ------------------------------------------------------------------ Tier 2
with tabs[3]:
    st.header("Tier 2: each classifier on products of its own category")
    if need_comparison():
        c, k = champion["report"], candidate["report"]
        table = analysis.tier2_table(c, k)
        metric = st.radio("Metric", ["accuracy", "macro_f1"], horizontal=True)
        st.altair_chart(paired_bars(table, "category", f"champion_{metric}", f"candidate_{metric}", f"Tier 2 {metric} by category"), width="stretch")
        st.dataframe(style_diff(table, ["accuracy_difference", "macro_f1_difference"]), hide_index=True, width="stretch")
        st.caption("Only categories present in the evaluation set appear. Models whose package is unchanged score identically in both systems.")
        category = st.selectbox("Confusion matrix for", table["category"].tolist())
        normalize = st.toggle("Normalize rows (recall)", value=True, key="t2norm")
        left, right = st.columns(2)
        for col, system, name in ((left, champion, "Champion"), (right, candidate, "Candidate")):
            matrix = analysis.confusion_matrix(system["confusion"], "tier2_individual", category)
            col.altair_chart(heatmap(matrix, normalize, f"{name}: {category}"), width="stretch")
        st.write("**End-to-end accuracy by Tier-1 category**")
        by_cat = analysis.group_table(champion["groups"], candidate["groups"], "tier1_category")
        st.dataframe(style_diff(by_cat, ["e2e_accuracy_difference", "tier1_accuracy_difference"]), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Statistical comparison
with tabs[4]:
    st.header("Statistical comparison")
    if comparison is None:
        st.info("Select a comparison (sidebar).")
    else:
        st.caption("McNemar compares the discordant pairs (one system right, the other wrong). It assumes independent pairs, which products "
                   "from one client are not, so it is a diagnostic; the promotion check uses the client-clustered interval.")
        stats = report.statistics_table(comparison)
        st.dataframe(style_diff(stats, ["difference"]), hide_index=True, width="stretch")
        scope = st.selectbox("Paired table for", stats["scope"].tolist())
        raw = comparison["system_e2e"] if scope == "system end-to-end" else comparison["tier1"] if scope == "tier 1" else comparison["models"][scope]
        t = raw["paired_table"]
        left, right = st.columns(2)
        left.write("**Paired correctness**")
        left.dataframe(pd.DataFrame([[t["both_correct"], t["candidate_only_correct"]], [t["champion_only_correct"], t["both_wrong"]]],
                                    index=["candidate correct", "candidate wrong"], columns=["champion correct", "champion wrong"]), width="stretch")
        right.write(f"McNemar ({raw['mcnemar']['method']}): p = {raw['mcnemar']['p_value']:.4g}")
        ci = raw["clustered"]
        right.write("Client-clustered 95% interval of the difference: " + ("n/a" if ci["ci_low"] is None else f"[{ci['ci_low'] * 100:+.2f}, {ci['ci_high'] * 100:+.2f}] pts, "
                                                                           f"bootstrap p = {ci['bootstrap_p_value']:.4g} ({ci['n_clusters']} clients)"))
        right.write(f"Unique-product sensitivity (n={raw['unique_text']['n']}): p = {raw['unique_text']['mcnemar']['p_value']:.4g}")

# ------------------------------------------------------------------ Client analysis
with tabs[5]:
    st.header("Client analysis")
    if need_comparison():
        clients = analysis.group_table(champion["groups"], candidate["groups"], "client")
        floor = st.slider("Minimum examples per client", 1, int(clients["n"].max()), min(30, int(clients["n"].max())))
        clients = clients[clients["n"] >= floor]
        weak = st.slider("Flag clients with end-to-end accuracy below", 0.0, 1.0, 0.6, 0.05)
        clients = clients.assign(weak=clients["candidate_e2e_accuracy"] < weak)
        st.write(f"{len(clients)} clients shown · {int(clients['weak'].sum())} below {weak:.0%} · "
                 f"{int((clients['e2e_accuracy_difference'] < 0).sum())} regressed · {int((clients['e2e_accuracy_difference'] > 0).sum())} improved")
        st.altair_chart(alt.Chart(clients).mark_circle(size=90).encode(
            x=alt.X("champion_e2e_accuracy:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("candidate_e2e_accuracy:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("e2e_accuracy_difference:Q", scale=alt.Scale(scheme="redyellowgreen", domainMid=0)), size=alt.Size("n:Q", legend=None),
            tooltip=["client", "n", "champion_e2e_accuracy", "candidate_e2e_accuracy", "e2e_accuracy_difference"]).properties(height=380)
            + alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#999", strokeDash=[4, 4]).encode(x="x", y="y"), width="stretch")
        st.caption("Points below the dashed line are clients where the candidate is worse.")
        st.dataframe(style_diff(clients, ["e2e_accuracy_difference", "tier1_accuracy_difference"]), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Error analysis
with tabs[6]:
    st.header("Error analysis")
    if need_comparison():
        errors = analysis.error_changes(champion["scored"], candidate["scored"])
        introduced, corrected = errors[errors["change"] == "introduced"], errors[errors["change"] == "corrected"]
        cols = st.columns(3)
        cols[0].metric("Newly introduced errors (regressions)", len(introduced))
        cols[1].metric("Corrected errors", len(corrected))
        cols[2].metric("Net", len(corrected) - len(introduced))
        left, right = st.columns(2)
        category = left.multiselect("Tier-1 category", sorted(errors["tier_1_category"].unique()))
        client = right.multiselect("Client", sorted(errors["client_id"].astype(str).unique()))
        view = errors
        if category:
            view = view[view["tier_1_category"].isin(category)]
        if client:
            view = view[view["client_id"].astype(str).isin(client)]
        which = st.radio("Show", ["introduced", "corrected"], horizontal=True)
        view = view[view["change"] == which].drop(columns=["example_id", "change"])
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button("Download these rows (CSV)", view.to_csv(index=False), file_name=f"{which}_errors.csv", mime="text/csv")

# ------------------------------------------------------------------ Promotion
with tabs[7]:
    st.header("Promotion")
    if comparison is None:
        st.info("Select a comparison (sidebar).")
    else:
        decision = comparison["decision"]
        st.subheader(f"{VERDICT_ICON.get(decision['verdict'], '')} Recommendation: {decision['verdict'].upper()}")
        verdict_text = {"promote": "All checks passed: the evidence supports promoting this candidate.",
                        "reject": "A performance check failed: do not promote.",
                        "inconclusive": "No performance check failed, but the evidence is not sufficient (for example too few clients).",
                        "no_change": "The candidate system is identical to the champion."}
        st.write(verdict_text[decision["verdict"]])
        checks = pd.DataFrame(decision["checks"])
        if len(checks):
            checks["value"] = checks["value"].map(report.value_text)
            st.dataframe(checks.style.map(lambda ok: "" if ok else "background-color:#fdecea", subset=["passed"]), hide_index=True, width="stretch")

        st.subheader("Registry")
        try:
            state, decisions = cached_registry(uri, prefix)
            live = state["live_release"]
            st.write("Live release: " + ("none yet — run `python scripts/registry.py init-release`" if live is None else
                                         f"**{live['release']}** ({live['action']}, {live['created_at']}, system `{live['system_id']}`)"))
            if state["drift"]:
                st.error(f"Champion aliases differ from the live release for: {', '.join(state['drift'])}")
            champs = pd.DataFrame([{"model": k, "champion_version": f"v{m['version']}", **({"in_live_release": f"v{live['models'][k]['version']}"} if live else {})}
                                   for k, m in state["champions"].items()])
            st.dataframe(champs, hide_index=True, width="stretch")
            with st.expander("Promotion decisions"):
                st.dataframe(pd.DataFrame(decisions), hide_index=True, width="stretch")
        except Exception as exc:
            st.info(f"Registry not available for this MLflow/prefix: {exc}")

        env_flag = f" --env {os.environ['ML_PLATFORM_ENV']}" if os.environ.get("ML_PLATFORM_ENV") else ""
        st.subheader("Next steps")
        st.caption("The dashboard is read-only. Promotion is done from the command line so it is explicit and audited.")
        st.code(f"python scripts/registry.py{env_flag} approve --comparison {selected_run} --note \"<why>\"\n"
                f"python scripts/registry.py{env_flag} promote --comparison {selected_run}          # dry run\n"
                f"python scripts/registry.py{env_flag} promote --comparison {selected_run} --yes", language="bash")

    if champion is not None:
        html_report = report.build_report(comparison, champion["report"], candidate["report"], champion["groups"], candidate["groups"], champion["scored"], candidate["scored"])
        st.download_button("⬇ Download HTML report", html_report, file_name=f"comparison_{comparison['candidate_system_id']}_vs_{comparison['champion_system_id']}.html",
                           mime="text/html", type="primary")
