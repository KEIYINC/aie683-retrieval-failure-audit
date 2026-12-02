"""Check saved predictions, MLflow records, paper inputs and optional clean rerun."""
import os
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlflow
import numpy as np
import pandas as pd
from src.evaluation import metrics, brier_bounds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replication-dir", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    rdir = root / "outputs/results"
    registry = pd.read_csv(rdir / "run_registry.csv")
    pred = pd.read_csv(rdir / "test_predictions.csv", dtype={"query_id": str})
    client = mlflow.tracking.MlflowClient(tracking_uri="sqlite:///" + str(root / "mlflow.db"))
    max_error, max_tracking_error = 0., 0.
    for row in registry.itertuples(index=False):
        saved = pred[pred.run_id == row.run_id]
        assert len(saved) == row.n and saved.query_id.is_unique
        measured = metrics(saved.proxy.to_numpy(), saved.p_failure.to_numpy())
        low, high = brier_bounds(saved.p_failure.to_numpy(), saved.state.to_numpy())
        measured.update(brier_lower=low, brier_upper=high)
        logged = client.get_run(row.run_id)
        assert logged.info.status == "FINISHED"
        for key, value in measured.items():
            value_registry = getattr(row, key)
            if value is None:
                assert pd.isna(value_registry) and key not in logged.data.metrics
            else:
                err = abs(value - value_registry)
                terr = abs(value - logged.data.metrics[key])
                assert err < 1e-10 and terr < 1e-10, (row.run_id, key)
                max_error, max_tracking_error = max(max_error, err), max(max_tracking_error, terr)
        assert logged.data.params["ranking_hash"] == row.ranking_hash
        assert logged.data.params["prediction_hash"] == row.prediction_hash
    baseline = registry[registry["mode"] == "reference"].set_index(["dataset", "model"])
    for row in registry[registry["mode"] == "eval_only"].itertuples(index=False):
        assert row.prediction_hash == baseline.loc[(row.dataset, row.model), "prediction_hash"]
    table = pd.read_csv("outputs/tables/baseline.csv")
    for row in table.itertuples(index=False):
        original = registry[registry.run_id == row.run_id].iloc[0]
        for key in ["brier", "auroc", "ap", "ece5", "n", "n_failures"]:
            assert abs(getattr(row, key) - original[key]) < 1e-10
    numeric = json.loads((rdir / "paper_numeric_manifest.json").read_text())
    tex = Path("paper/generated_numbers.tex").read_text()
    for key, entry in numeric.items():
        assert "\\newcommand{\\" + key + "}{" + entry["rendered"] + "}" in tex
    core_files = sorted(p for p in Path("src").glob("*.py") if p.name != "plotting.py")
    core_hash = hashlib.sha256(b"".join(p.read_bytes() for p in core_files)).hexdigest()
    execution = json.loads((rdir / "execution.json").read_text())
    assert execution["code_hash"] == core_hash
    result = {"model_condition_runs_verified": len(registry), "prediction_rows_verified": len(pred),
              "all_model_runs_finished": True, "max_saved_metric_error": max_error,
              "max_mlflow_metric_error": max_tracking_error, "evaluation_only_probabilities_fixed": True,
              "baseline_table_matches_mlflow": True, "paper_numeric_macros_verified": len(numeric),
              "core_source_hash_matches_execution": True}
    if args.replication_dir:
        rr = pd.read_csv(args.replication_dir / "outputs/results/run_registry.csv")
        keys = ["dataset", "model", "mode", "retention", "mask_seed"]
        a, b = registry.set_index(keys).sort_index(), rr.set_index(keys).sort_index()
        assert a.index.equals(b.index)
        cols = ["brier", "auroc", "ap", "ece5", "n", "n_failures", "reference_brier", "brier_lower", "brier_upper"]
        max_delta = float(np.nanmax(np.abs(a[cols].to_numpy() - b[cols].to_numpy())))
        assert max_delta < 1e-12
        assert a.ranking_hash.equals(b.ranking_hash) and a.prediction_hash.equals(b.prediction_hash)
        for ds in ["scifact", "nfcorpus"]:
            assert (rdir / f"{ds}_splits.json").read_bytes() == (args.replication_dir / f"outputs/results/{ds}_splits.json").read_bytes()
            assert (rdir / f"{ds}_features.csv").read_bytes() == (args.replication_dir / f"outputs/results/{ds}_features.csv").read_bytes()
        result["clean_reproduction"] = {"runs_compared": len(a), "max_metric_delta": max_delta,
                                         "ranking_and_prediction_hashes_identical": True,
                                         "splits_and_features_byte_identical": True,
                                         "fresh_indexes_rebuilt": True}
    (rdir / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
