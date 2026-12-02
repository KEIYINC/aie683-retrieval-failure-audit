import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/aie683-matplotlib")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import yaml
import mlflow
from threadpoolctl import threadpool_limits
from src.data import load_dataset, sha256_file
from src.retrieval import retrieve, ranking_hash
from src.features import make_features
from src.labels import label_queries
from src.masking import mask_qrels
from src.splits import make_splits
from src.evaluation import metrics, brier_bounds, bootstrap_mean
from src.models import FAMILIES, candidates, fit_model, predict, fit_calibrator, logit


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def run(args):
    root = Path.cwd()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for folder in ["outputs/results", "outputs/figures", "outputs/tables", "cache"]:
        Path(folder).mkdir(parents=True, exist_ok=True)
    versions = {p: importlib.metadata.version(p) for p in
                ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "mlflow-skinny", "rank-bm25"]}
    versions["python"] = sys.version
    save_json(Path("outputs/results/environment.json"), versions)
    # Plot generation is downstream of experiments and excluded from the core hash.
    core_files = sorted(p for p in Path("src").glob("*.py") if p.name != "plotting.py")
    code_hash = hashlib.sha256(b"".join(p.read_bytes() for p in core_files)).hexdigest()
    protocol_hash = sha256_file(args.config)
    save_json(Path("outputs/results/source_manifest.json"),
              {"core_module_files": [str(p) for p in core_files], "core_modules_hash": code_hash,
               "file_hashes": {str(p): sha256_file(p) for p in core_files + [Path(__file__), Path(args.config)]}})
    mlflow.set_tracking_uri("sqlite:///" + str(root / "mlflow.db"))
    if mlflow.get_experiment_by_name(args.experiment_name) is None:
        mlflow.create_experiment(args.experiment_name, artifact_location=(root / "outputs/mlartifacts").as_uri())
    mlflow.set_experiment(args.experiment_name)
    registry, predictions, audits, choices, mask_audits, selection_rows = [], [], [], {}, [], []
    start_all = time.perf_counter()
    for name in cfg["datasets"]:
        corpus, queries, qrels, audit = load_dataset(Path(args.data_dir) / name)
        ids = sorted(queries)
        cache = Path("cache") / f"{name}_bm25.json"
        signature = hashlib.sha256((audit["dataset_hash"] + json.dumps({k: cfg[k] for k in ["bm25", "tokenizer", "top_k"]}, sort_keys=True)).encode()).hexdigest()
        t0 = time.perf_counter()
        if cache.exists() and json.loads(cache.read_text()).get("signature") == signature:
            saved = json.loads(cache.read_text())
            rankings = saved["rankings"]
            retrieval_seconds = saved["retrieval_seconds"]
        else:
            rankings = retrieve(corpus, queries, cfg["top_k"])
            retrieval_seconds = time.perf_counter() - t0
            save_json(cache, {"signature": signature, "retrieval_seconds": retrieval_seconds, "rankings": rankings})
        rhash = ranking_hash(rankings)
        X = make_features(queries, rankings)
        xhash = hashlib.sha256(X.to_csv().encode()).hexdigest()
        X.to_csv(f"outputs/results/{name}_features.csv", index_label="query_id")
        # A deterministic rerun on actual first three queries tests the index/cache path.
        check_ids = ids[:3]
        rerun = retrieve(corpus, {q: queries[q] for q in check_ids}, cfg["top_k"])
        assert rerun == {q: rankings[q] for q in check_ids}
        y, states = label_queries(ids, rankings, qrels)
        labels = dict(zip(ids, y))
        split = make_splits(ids, y, cfg["split_seed"])
        save_json(Path(f"outputs/results/{name}_splits.json"), split)
        pd.DataFrame([{"dataset": name, "query_id": q, "split": part,
                       "proxy": int(labels[q]), "state": str(states[ids.index(q)])}
                      for part, qs in split.items() for q in qs]).to_csv(f"outputs/results/{name}_split_labels.csv", index=False)
        audit.update(dataset=name, retriever="BM25", ranking_hash=rhash, feature_hash=xhash,
                     retrieval_seconds=retrieval_seconds, confirmed_hits=int(sum(states == "hit")),
                     confirmed_failures=int(sum(states == "failure")), unresolved=int(sum(states == "unresolved")),
                     missing_top5=sum(d not in qrels.get(q, {}) for q in ids for d in rankings[q]["doc_ids"][:5]),
                     **{f"n_{part}": len(qs) for part, qs in split.items()})
        audits.append(audit)
        save_json(Path(f"outputs/results/{name}_audit.json"), audit)
        train, tune, cal, test = [split[k] for k in ["train", "tune", "cal", "test"]]
        ytrain, ytune, ycal, ytest = [np.array([labels[q] for q in qs]) for qs in [train, tune, cal, test]]
        selected = {}
        for family in FAMILIES:
            trials = []
            for params in candidates(family):
                model = fit_model(family, params, X.loc[train], ytrain, cfg["model_seed"])
                loss = metrics(ytune, predict(model, family, X.loc[tune]))["brier"]
                trials.append((loss, params))
                selection_rows.append({"dataset": name, "family": family, "params": json.dumps(params), "tuning_brier": loss})
            selected[family] = min(trials, key=lambda r: r[0])[1]
        choices[name] = selected
        # Persist all selection decisions before any held-out metric is calculated.
        save_json(Path("outputs/results/selected_hyperparameters.json"), choices)

        def fit_predictions(train_labels):
            results = {}
            for family in FAMILIES:
                tfit = time.perf_counter()
                model = fit_model(family, selected[family], X.loc[train], train_labels, cfg["model_seed"])
                p = predict(model, family, X.loc[test])
                entry = {"p": p, "family": family, "calibrated": False,
                         "fit_seconds": time.perf_counter() - tfit,
                         "single_class_fallback": bool(len(np.unique(train_labels)) < 2)}
                results[family] = entry
                if family != "constant":
                    calibrator = fit_calibrator(ycal, predict(model, family, X.loc[cal]))
                    if calibrator is not None:
                        results[family + "_platt"] = {**entry, "p": calibrator.predict_proba(logit(p))[:, 1], "calibrated": True}
            return results

        base = fit_predictions(ytrain)
        save_json(Path(f"outputs/results/{name}_calibration.json"),
                  {"n_cal": len(cal), "class_counts": np.bincount(ycal, minlength=2).tolist(),
                   "calibrated_models": [m for m in base if m.endswith("_platt")],
                   "rule": "At least 5 calibration queries in each class and nonconstant predictions; reference calibration labels always fixed"})

        def record(mode, rate, seed, fitted, target, target_states, train_labels):
            assert ranking_hash(rankings) == rhash
            assert hashlib.sha256(make_features(queries, rankings).to_csv().encode()).hexdigest() == xhash
            for mname, item in fitted.items():
                p = item["p"]
                measured = metrics(target, p)
                ref_measured = metrics(ytest, p)
                lower, upper = brier_bounds(p, target_states)
                phash = hashlib.sha256(p.tobytes()).hexdigest()
                with mlflow.start_run(run_name=f"{name}-{mname}-{mode}-r{rate}-s{seed}") as active:
                    params = {"dataset": name, "dataset_hash": audit["dataset_hash"], "retriever": "BM25Okapi",
                              "bm25_parameters": json.dumps(cfg["bm25"]), "top_k": cfg["top_k"],
                              "family": item["family"], "model": mname, "calibrated": item["calibrated"],
                              "hyperparameters": json.dumps(selected[item["family"]]), "split_seed": cfg["split_seed"],
                              "model_seed": cfg["model_seed"], "mask_seed": seed, "retention": rate, "mask_mode": mode,
                              "mask_protocol": cfg["mask_protocol"], "calibration_labels": "unmasked reference, disjoint from tuning/test",
                              "feature_configuration": "12 score/query-only; dispersion uses score_std5 alone",
                              "ranking_hash": rhash, "feature_hash": xhash, "prediction_hash": phash,
                              "code_hash": code_hash, "protocol_hash": protocol_hash,
                              "software_versions": json.dumps(versions), "train_n": len(train), "tuning_n": len(tune),
                              "calibration_n": len(cal), "test_n": len(test), "train_proxy_failures": int(train_labels.sum()),
                              "single_class_fallback": item["single_class_fallback"]}
                    mlflow.log_params(params)
                    logged = {k: v for k, v in measured.items() if v is not None}
                    logged.update({"reference_" + k: v for k, v in ref_measured.items() if v is not None})
                    logged.update(brier_lower=lower, brier_upper=upper, fit_seconds=item["fit_seconds"], retrieval_seconds=retrieval_seconds)
                    mlflow.log_metrics(logged)
                    run_id = active.info.run_id
                    pred = [{"dataset": name, "query_id": q, "model": mname, "mode": mode, "retention": rate,
                             "mask_seed": seed, "p_failure": float(pi), "proxy": int(yi), "reference_proxy": int(yr),
                             "state": str(st), "run_id": run_id}
                            for q, pi, yi, yr, st in zip(test, p, target, ytest, target_states)]
                    mlflow.log_dict({"metrics": logged, "parameters": params, "predictions": pred}, "run_evidence.json")
                    mlflow.log_dict(audit, "dataset_audit.json")
                registry.append({"dataset": name, "model": mname, "family": item["family"], "mode": mode,
                                 "retention": rate, "mask_seed": seed, "run_id": run_id, "prediction_hash": phash,
                                 **measured, "reference_brier": ref_measured["brier"], "brier_lower": lower, "brier_upper": upper,
                                 "train_failures": int(train_labels.sum()), "ranking_hash": rhash})
                predictions.extend(pred)

        _, ref_test_states = label_queries(test, rankings, qrels)
        record("reference", 1.0, 42, base, ytest, ref_test_states, ytrain)
        for seed in cfg["mask_seeds"]:
            for rate in cfg["retention_rates"]:
                masked = mask_qrels(qrels, rate, seed)
                ym, sm = label_queries(ids, rankings, masked)
                if rate == 1:
                    assert np.array_equal(ym, y)
                mask_audits.append({"dataset": name, "mask_seed": seed, "retention": rate,
                                    "retained_qrels": sum(map(len, masked.values())), "total_qrels": audit["qrels"],
                                    "query_n": len(ids), "proxy_failures": int(ym.sum()), "proxy_prevalence": float(ym.mean()),
                                    "hit_to_unresolved": int(np.sum((y == 0) & (ym == 1))),
                                    "failure_to_hit": int(np.sum((y == 1) & (ym == 0))), "ranking_hash": rhash})
                if rate == 1:
                    continue  # one actual full-retention fit; no duplicate baseline runs
                ymasked_train, _ = label_queries(train, rankings, masked)
                ymasked_test, smasked_test = label_queries(test, rankings, masked)
                trained = fit_predictions(ymasked_train)
                record("eval_only", rate, seed, base, ymasked_test, smasked_test, ytrain)
                record("train_only", rate, seed, trained, ytest, ref_test_states, ymasked_train)
                record("both", rate, seed, trained, ymasked_test, smasked_test, ymasked_train)
        pd.DataFrame(registry).to_csv("outputs/results/run_registry.csv", index=False)
        pd.DataFrame(predictions).to_csv("outputs/results/test_predictions.csv", index=False)
        pd.DataFrame(mask_audits).to_csv("outputs/results/mask_audit.csv", index=False)
        print(f"{name}: {len(ids)} queries, splits {[(k,len(v)) for k,v in split.items()]}, {len(registry)} cumulative runs", flush=True)
    pd.DataFrame(selection_rows).to_csv("outputs/results/model_selection.csv", index=False)
    save_json(Path("outputs/results/dataset_audits.json"), audits)
    save_json(Path("outputs/results/execution.json"), {"elapsed_seconds": time.perf_counter() - start_all,
              "runs": len(registry), "code_hash": code_hash, "protocol_hash": protocol_hash,
              "experiment_name": args.experiment_name, "config": cfg})
    # One aggregate artifact run keeps plots/tables and the entire registry traceable.
    print("Completed", len(registry), "model/condition evaluation runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config", default="configs/progress.yaml")
    parser.add_argument("--experiment-name", default="aie683-retrieval-failure-progress")
    with threadpool_limits(limits=2):
        run(parser.parse_args())
