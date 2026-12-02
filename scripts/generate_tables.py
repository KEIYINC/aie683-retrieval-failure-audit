"""Recompute every reported summary from the completed model/run evidence.

Repeated judgment masks are first averaged within query. Bootstrap confidence
intervals resample queries, so repeated masks never inflate the effective N.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/aie683-matplotlib")
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
import numpy as np
import pandas as pd

from src.evaluation import bootstrap_mean, metrics
from src.plotting import make_figures, MODEL_LABELS


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def records(frame):
    # JSON round trip maps pandas/numpy types and missing metrics to ordinary JSON.
    return json.loads(frame.to_json(orient="records"))


def checked_inputs(result_dir):
    if not (result_dir / "execution.json").exists():
        raise RuntimeError("Experiments are incomplete: execution.json is missing")
    execution = json.loads((result_dir / "execution.json").read_text())
    registry = pd.read_csv(result_dir / "run_registry.csv")
    predictions = pd.read_csv(result_dir / "test_predictions.csv", dtype={"query_id": str})
    masks = pd.read_csv(result_dir / "mask_audit.csv")
    audits = json.loads((result_dir / "dataset_audits.json").read_text())
    if len(registry) != execution["runs"] or registry.run_id.duplicated().any():
        raise ValueError("Run registry length/uniqueness does not match completed execution")
    if set(registry.run_id) != set(predictions.run_id):
        raise ValueError("Run registry and predictions do not cover the same runs")
    measured_by_run = registry.set_index("run_id")
    for run_id, frame in predictions.groupby("run_id", sort=False):
        if frame.query_id.duplicated().any():
            raise ValueError(f"Repeated query in run {run_id}")
        recomputed = metrics(frame.proxy.to_numpy(), frame.p_failure.to_numpy())
        row = measured_by_run.loc[run_id]
        for metric in ("brier", "auroc", "ap", "ece5", "n", "n_failures"):
            observed, logged = recomputed[metric], row[metric]
            if observed is None:
                assert pd.isna(logged), (run_id, metric)
            elif not np.isclose(observed, logged, atol=1e-12, rtol=1e-10):
                raise ValueError(f"Saved prediction/metric mismatch: {run_id} {metric}")
    predictions["loss"] = (predictions.p_failure - predictions.proxy) ** 2
    predictions["reference_loss"] = (predictions.p_failure - predictions.reference_proxy) ** 2
    return execution, registry, predictions, masks, audits


def baseline_table(registry, predictions, seed, repetitions):
    rows = []
    for row in registry[registry["mode"] == "reference"].itertuples(index=False):
        pred = predictions[predictions.run_id == row.run_id]
        mean, low, high = bootstrap_mean(pred.loss.to_numpy(), seed=seed, n_boot=repetitions)
        rows.append({
            "dataset": row.dataset, "retriever": "BM25Okapi", "model": row.model,
            "brier": mean, "brier_ci_low": low, "brier_ci_high": high,
            "auroc": row.auroc, "ap": row.ap, "ece5": row.ece5,
            "n": row.n, "n_failures": row.n_failures, "prevalence": row.prevalence,
            "mean_prediction": row.mean_prediction,
            "brier_ambiguity_lower": row.brier_lower, "brier_ambiguity_upper": row.brier_upper,
            "run_id": row.run_id,
        })
    return pd.DataFrame(rows)


def masking_table(registry, predictions, baseline, seed, repetitions):
    rows = []
    group_cols = ["dataset", "model", "mode", "retention"]
    refs = baseline.set_index(["dataset", "model"]).brier.to_dict()
    for keys, frame in predictions.groupby(group_cols, sort=False):
        dataset, model, mode, retention = keys
        per_query = frame.groupby("query_id").loss.mean()
        # This mean equals the seed-average Brier, with effective N=query count.
        mean, low, high = bootstrap_mean(per_query.to_numpy(), seed=seed, n_boot=repetitions)
        rr = registry[(registry.dataset == dataset) & (registry.model == model)
                      & (registry["mode"] == mode) & (registry.retention == retention)]
        if not np.isclose(mean, rr.brier.mean(), atol=1e-12):
            raise ValueError("Per-query and per-mask means disagree")
        rows.append({
            "dataset": dataset, "model": model, "mode": mode, "retention": retention,
            "brier_mean": mean, "brier_ci_low": low, "brier_ci_high": high,
            "brier_seed_min": float(rr.brier.min()), "brier_seed_max": float(rr.brier.max()),
            "delta_brier_from_reference": mean - refs[(dataset, model)],
            "reference_brier_mean": float(rr.reference_brier.mean()),
            "auroc_seed_mean": float(rr.auroc.mean()) if rr.auroc.notna().any() else None,
            "ap_seed_mean": float(rr.ap.mean()) if rr.ap.notna().any() else None,
            "ece5_seed_mean": float(rr.ece5.mean()), "proxy_prevalence_seed_mean": float(rr.prevalence.mean()),
            "mean_prediction_seed_mean": float(rr.mean_prediction.mean()),
            "brier_ambiguity_lower_mean": float(rr.brier_lower.mean()),
            "brier_ambiguity_upper_mean": float(rr.brier_upper.mean()),
            "n_queries": len(per_query), "n_masks": len(rr),
            "n_defined_auroc": int(rr.auroc.notna().sum()), "n_defined_ap": int(rr.ap.notna().sum()),
            "run_ids": "|".join(rr.run_id),
        })
    return pd.DataFrame(rows)


def paired_comparison_table(predictions, seed, repetitions):
    rows = []
    for dataset, frame in predictions[predictions["mode"] == "reference"].groupby("dataset", sort=False):
        for left, right in [("logistic", "constant"), ("hist_gb", "logistic")]:
            a = frame[frame.model == left].set_index("query_id").sort_index()
            b = frame[frame.model == right].set_index("query_id").sort_index()
            if not a.index.equals(b.index) or not a.reference_proxy.equals(b.reference_proxy):
                raise ValueError("Paired comparison query/label mismatch")
            mean, low, high = bootstrap_mean((a.loss - b.loss).to_numpy(), seed=seed, n_boot=repetitions)
            rows.append({"dataset": dataset, "model_left": left, "model_right": right,
                         "difference_definition": "Brier(left) minus Brier(right); negative favors left",
                         "brier_difference": mean, "ci_low": low, "ci_high": high, "n": len(a),
                         "left_run_id": a.run_id.iloc[0], "right_run_id": b.run_id.iloc[0]})
    return pd.DataFrame(rows)


def preferred_model_table(registry):
    raw = registry[registry.model.isin(MODEL_LABELS)]
    references = {}
    for dataset, frame in raw[raw["mode"] == "reference"].groupby("dataset", sort=False):
        references[dataset] = frame.sort_values(["brier", "model"]).iloc[0].model
    rows = []
    for keys, frame in raw.groupby(["dataset", "mode", "retention", "mask_seed"], sort=False):
        dataset, mode, retention, seed = keys
        if set(frame.model) != set(MODEL_LABELS):
            raise ValueError("A condition does not contain all four raw baselines")
        ordered = frame.sort_values(["brier", "model"])
        best = ordered.iloc[0]
        rows.append({"dataset": dataset, "mode": mode, "retention": retention, "mask_seed": seed,
                     "preferred_model": best.model, "preferred_brier": float(best.brier),
                     "reference_preferred_model": references[dataset],
                     "changed_from_reference": bool(best.model != references[dataset]),
                     "tied_at_minimum": int(np.isclose(frame.brier, best.brier, atol=1e-12, rtol=0).sum()) > 1,
                     "margin_to_second": float(ordered.iloc[1].brier - best.brier),
                     "preferred_run_id": best.run_id,
                     "comparison_run_ids": "|".join(ordered.run_id)})
    return pd.DataFrame(rows)


def prevalence_table(masks):
    rows = []
    for (dataset, retention), frame in masks.groupby(["dataset", "retention"], sort=False):
        rows.append({"dataset": dataset, "retention": retention, "n_masks": len(frame),
                     "n_queries": int(frame.query_n.iloc[0]),
                     "proxy_failure_mean": float(frame.proxy_prevalence.mean()),
                     "proxy_failure_min": float(frame.proxy_prevalence.min()),
                     "proxy_failure_max": float(frame.proxy_prevalence.max()),
                     "proxy_failures_mean": float(frame.proxy_failures.mean()),
                     "retained_qrels_mean": float(frame.retained_qrels.mean()),
                     "hit_to_unresolved_mean": float(frame.hit_to_unresolved.mean()),
                     "hit_to_unresolved_min": int(frame.hit_to_unresolved.min()),
                     "hit_to_unresolved_max": int(frame.hit_to_unresolved.max()),
                     "failure_to_hit_total": int(frame.failure_to_hit.sum())})
    return pd.DataFrame(rows)


def main(args):
    root = Path.cwd()
    result_dir, table_dir = root / "outputs/results", root / "outputs/tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    execution, registry, predictions, masks, audits = checked_inputs(result_dir)
    cfg = execution["config"]
    seed = cfg.get("bootstrap_seed", 42)
    repetitions = cfg.get("bootstrap_repetitions", 2000)
    baseline = baseline_table(registry, predictions, seed, repetitions)
    masking = masking_table(registry, predictions, baseline, seed, repetitions)
    paired = paired_comparison_table(predictions, seed, repetitions)
    preferred = preferred_model_table(registry)
    prevalence = prevalence_table(masks)
    for name, frame in [("baseline", baseline), ("masking_summary", masking),
                        ("paired_comparisons", paired), ("preferred_model_by_mask", preferred),
                        ("proxy_prevalence", prevalence)]:
        frame.to_csv(table_dir / f"{name}.csv", index=False, float_format="%.12g")
    figures = make_figures(registry, masks, root / "outputs/figures")
    switches = preferred[preferred["mode"] != "reference"].groupby(["dataset", "mode", "retention"], sort=False).agg(
        changed=("changed_from_reference", "sum"), conditions=("changed_from_reference", "size")).reset_index()
    findings = {
        "source_execution": execution,
        "registry_sha256": hashlib.sha256((result_dir / "run_registry.csv").read_bytes()).hexdigest(),
        "bootstrap": {"unit": "query", "repetitions": repetitions, "seed": seed,
                      "mask_aggregation": "Within-query mean loss across repeated masks before query resampling",
                      "interval": "percentile 95%; not an outcome-ambiguity bound"},
        "figure_bands": "Minimum and maximum across five mask seeds; these bands are not confidence intervals",
        "dataset_audits": audits,
        "baseline": records(baseline), "paired_comparisons": records(paired),
        "proxy_prevalence": records(prevalence), "preferred_model_switches": records(switches),
        "successful_model_condition_runs": len(registry),
        "successful_runs_by_dataset": {d: int(n) for d, n in registry.groupby("dataset").size().items()},
        "figures": [str(Path(p).relative_to(root)) for p in figures],
        "validation": "All saved per-run Brier, AUROC, AP, ECE and class counts recomputed from per-query evidence and matched",
    }
    save_json(result_dir / "findings.json", findings)
    mlflow.set_tracking_uri("sqlite:///" + str(root / "mlflow.db"))
    mlflow.set_experiment(execution["experiment_name"])
    with mlflow.start_run(run_name="progress-report-aggregate-artifacts") as run:
        artifact_run = {"run_id": run.info.run_id, "experiment_name": execution["experiment_name"],
                        "role": "Recomputed report tables, query-bootstrap summaries and measured figures",
                        "input_registry_sha256": findings["registry_sha256"]}
        save_json(result_dir / "report_artifact_run.json", artifact_run)
        findings["report_artifact_run_id"] = run.info.run_id
        save_json(result_dir / "findings.json", findings)
        mlflow.log_params({"role": "report_aggregation", "bootstrap_unit": "query", "bootstrap_seed": seed,
                           "bootstrap_repetitions": repetitions, "source_model_runs": len(registry),
                           "registry_sha256": findings["registry_sha256"], "seed_band": "min-max; not confidence interval"})
        for row in baseline.itertuples(index=False):
            mlflow.log_metric(f"{row.dataset}_{row.model}_reference_brier", row.brier)
        mlflow.log_artifacts(str(table_dir), "tables")
        mlflow.log_artifacts(str(root / "outputs/figures"), "figures")
        mlflow.log_artifacts(str(result_dir), "results")
    print(json.dumps({"model_condition_runs": len(registry), "aggregate_artifact_run_id": artifact_run["run_id"],
                      "baseline_rows": len(baseline), "masking_summary_rows": len(masking),
                      "figures": findings["figures"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    main(parser.parse_args())
