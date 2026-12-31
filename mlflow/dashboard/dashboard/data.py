"""MLflow access for the dashboard. No Streamlit imports, so it can be tested and reused."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

TRAINING_METRICS = ["test_accuracy", "test_macro_f1", "holdout_accuracy", "holdout_macro_f1", "epochs_run"]


def _when(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, timezone.utc)


def model_key_of(experiment_name: str, prefix: str) -> str | None:
    """``product-classifier-tier2-Footwear`` -> ``tier2/Footwear``; ``None`` for non-training experiments."""
    rest = experiment_name.removeprefix(f"{prefix}-")
    if rest == "tier1":
        return "tier1"
    return "tier2/" + rest.removeprefix("tier2-") if rest.startswith("tier2-") else None


def training_runs(client, prefix: str, max_per_experiment: int = 200) -> pd.DataFrame:
    """One row per training run (all 12 classifiers), with its dataset version and final metrics."""
    rows = []
    for experiment in client.search_experiments(filter_string=f"name LIKE '{prefix}-%'"):
        key = model_key_of(experiment.name, prefix)
        if key is None:
            continue
        for run in client.search_runs([experiment.experiment_id], order_by=["attributes.start_time DESC"], max_results=max_per_experiment):
            tags, metrics = run.data.tags, run.data.metrics
            rows.append({"run_id": run.info.run_id, "model": key, "status": run.info.status, "started": _when(run.info.start_time),
                         "dataset_version": tags.get("dataset_fingerprint", "legacy" if tags.get("legacy") == "true" else "unknown"),
                         "legacy": tags.get("legacy") == "true", "validation_passed": tags.get("validation_passed"),
                         "run_hash": tags.get("run_hash"), "git_commit": tags.get("git_commit"),
                         **{m: metrics.get(m) for m in TRAINING_METRICS},
                         "legacy_accuracy": metrics.get("legacy_test_accuracy", metrics.get("legacy_accuracy_all_rows")),
                         "legacy_macro_f1": metrics.get("legacy_test_macro_f1", metrics.get("legacy_macro_f1_on_answers"))})
    frame = pd.DataFrame(rows)
    if len(frame):
        for column in [*TRAINING_METRICS, "legacy_accuracy", "legacy_macro_f1"]:
            frame[column] = pd.to_numeric(frame[column])
        frame["test_accuracy"] = frame["test_accuracy"].fillna(frame["legacy_accuracy"])   # notebook-era runs carry legacy_* metrics
        frame["test_macro_f1"] = frame["test_macro_f1"].fillna(frame["legacy_macro_f1"])
    return frame.drop(columns=["legacy_accuracy", "legacy_macro_f1"], errors="ignore")


def metric_history(client, run_id: str, key: str) -> pd.DataFrame:
    history = client.get_metric_history(run_id, key)
    return pd.DataFrame({"step": [m.step for m in history], key: [m.value for m in history]})


def evaluation_runs(client, prefix: str, limit: int = 300) -> pd.DataFrame:
    """System evaluations (``kind=system_evaluation``) and comparisons (``kind=comparison``) logged by the evaluation pipelines."""
    experiment = client.get_experiment_by_name(f"{prefix}-evaluation")
    if experiment is None:
        return pd.DataFrame(columns=["run_id", "kind", "started"])
    rows = []
    for run in client.search_runs([experiment.experiment_id], order_by=["attributes.start_time DESC"], max_results=limit):
        t = run.data.tags
        rows.append({"run_id": run.info.run_id, "kind": t.get("kind"), "started": _when(run.info.start_time), "role": t.get("role"),
                     "system_id": t.get("system_id"), "evaluation_fingerprint": t.get("evaluation_fingerprint"),
                     "verdict": t.get("promotion_verdict"), "champion_system_id": t.get("champion_system_id"),
                     "candidate_system_id": t.get("candidate_system_id"), "changed_models": t.get("changed_models", ""),
                     "status": run.info.status})
    return pd.DataFrame(rows)


def _download(client, run_id: str, path: str) -> Path | None:
    tmp = tempfile.mkdtemp(prefix="dash-")
    try:
        return Path(client.download_artifacts(run_id, path, tmp))
    except Exception:
        return None


def load_json(client, run_id: str, path: str) -> dict | None:
    file = _download(client, run_id, path)
    return json.loads(file.read_text()) if file else None


def load_csv(client, run_id: str, path: str) -> pd.DataFrame | None:
    file = _download(client, run_id, path)
    return pd.read_csv(file) if file else None


def load_system_run(client, run_id: str) -> dict:
    """Report, per-group metrics, confusion matrices and scored predictions of one system evaluation run."""
    return {"report": load_json(client, run_id, "reports/system_report.json"), "structure": load_json(client, run_id, "reports/evaluation_set_structure.json"),
            "groups": load_csv(client, run_id, "data/groups.csv"), "confusion": load_csv(client, run_id, "data/confusion.csv"),
            "scored": load_csv(client, run_id, "data/predictions.csv")}


def find_system_run(runs: pd.DataFrame, system_id: str, evaluation_fingerprint: str) -> str | None:
    """Newest evaluation run of ``system_id`` on this evaluation set version."""
    match = runs[(runs["kind"] == "system_evaluation") & (runs["system_id"] == system_id) & (runs["evaluation_fingerprint"] == evaluation_fingerprint)]
    return None if match.empty else match.iloc[0]["run_id"]
