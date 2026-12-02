# When Unjudged Is Mistaken for Irrelevant

**Auditing Retrieval-Failure Predictions under Incomplete Relevance Judgments**

Umut Eren Keiyinci · AIE683 Machine Learning · Hacettepe University · Dr. Hakan Emekci

This progress study holds BM25 rankings fixed and measures how missing relevance judgments change a query-level failure proxy and the probabilities used to predict it. It executes four baseline families and three eligible sigmoid-calibrated variants on the 300 SciFact and 323 NFCorpus official benchmark-test queries. These pools are split internally for supervised prediction. There are no explicit negative qrels in either loaded test file: apparent failures are unresolved, not confirmed failed retrievals. The report makes that distinction throughout.

## Reproduce

Requirements: macOS/Linux, `uv` (execution used 0.13.12), CPython 3.12.14, and approximately 1 GB free disk space for the environment and evidence. Internet is needed for initial package and dataset downloads. No GPU, API key, or model service is used. The actual package versions are locked in `uv.lock`; `outputs/results/environment.json` records the executed environment. Use two numerical CPU threads as set in the runner.

Run from this repository's root:

```bash
uv sync --frozen --python 3.12.14
uv run python scripts/prepare_data.py
uv run python -m pytest -q
uv run python scripts/run_progress_experiments.py
uv run python scripts/generate_tables.py
uv run python scripts/build_paper_assets.py
uv run python scripts/verify_evidence.py
tectonic --keep-logs --keep-intermediates paper/progress_report.tex
```

`tectonic` is a separate LaTeX compiler; its initial run downloads the IEEE class, bibliography style, fonts, and TeX resources. The PDF is `paper/progress_report.pdf`. The generated TeX tables and numerical macros are imported from actual CSV evidence. The paper displays the measured evaluation-only Brier figure; both generated figures remain available as supplementary outputs. Shaded bands are the range of five masks, not confidence intervals.

To reuse an existing SciFact download, replace the preparation command with:

```bash
uv run python scripts/prepare_data.py --scifact-local /absolute/path/to/scifact
```

Preparation preserves an existing `data/scifact` or `data/nfcorpus` directory and validates it. For an independent clean download, use a new checkout or an empty data directory. The experiment runner uses cached rankings only when dataset checksums and retrieval configuration agree. Remove the two cached JSON ranking files to rebuild indexes; do not change qrels to repair metrics.

## Sources and exact experimental scope

- [SciFact BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip): 5,183 documents, 300 official test queries, 339 positive test qrels, zero explicit negative test qrels.
- [NFCorpus BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip): 3,633 documents, 323 official test queries, 12,334 positive test qrels, zero explicit negative test qrels.
- [Course project specification](https://github.com/hemekci/AIE683-Machine-Learning/blob/main/project/README.md) and [syllabus](https://github.com/hemekci/AIE683-Machine-Learning/blob/main/syllabus.md).

Only IDs in `qrels/test.tsv` enter each experimental pool. The 1,109/3,237 query strings in the query files are not all test queries. Original benchmark train/dev qrels are not mixed into this study. Corpus text is title plus body, tokenized with lowercase `[a-z0-9]+`, without stemming or stopword removal. BM25Okapi uses k1=1.5, b=.75, epsilon=.25 and stable lexicographic document-ID tie breaks. Top-50 rankings are cached; the target concerns the first five documents. This local BM25 setting is not an exact replication of a published BEIR BM25 score.

SciFact's internal train/tune/calibration/test counts are 180/30/30/60; NFCorpus's are 193/32/33/65. Seed 42 and reference-proxy stratification fix them before masking. The validation allocation is split into disjoint tuning and calibration queries. Scaling uses training data only. Hyperparameters are chosen on tuning Brier once, then frozen. The constant predicts training prevalence; the dispersion logistic uses top-five score SD; the multifeature logistic uses twelve query/score features; histogram boosting supplies a nonlinear comparator. Calibration uses reference labels, never held-out test labels, and requires at least five examples per class.

Retention probabilities are 1, .75, .50, .25 with nested uniform masks and seeds 42–46. `train_only` refits using masked training labels; `eval_only` reuses the full-reference predictions; `both` masks train and test. Tuning and calibration judgments stay unmasked in all settings. The separate all-query mask audit is a counterfactual descriptive analysis; its denominators are 300/323, whereas held-out performance uses 60/65. Bernoulli retention probabilities do not force exact retained counts.

Full retention is logged once. Each dataset has 46 conditions × seven model variants = 322 model-condition records; total 644, plus one report-artifact run. These are evaluations, not 644 independent fits. Repeated masks of a query are not independent observations. Intervals use 2,000 paired query-bootstrap draws; masking summaries average losses within query before resampling. Outcome-ambiguity Brier bounds answer a different question and are saved separately.

## Results and evidence

| Dataset | Constant Brier | Logistic Brier | Boosting Brier | Held-out failures / N |
|---|---:|---:|---:|---:|
| SciFact | 0.187531 | 0.142998 | 0.127888 | 15 / 60 |
| NFCorpus | 0.236727 | 0.199744 | 0.222583 | 25 / 65 |

At 25% evaluation-only retention, logistic Brier changes to 0.458466/0.312562 without changing its predictions. Across the whole benchmark pools, proxy prevalence changes from 24.67% to 79.80% and from 37.77% to 71.33%. All four reference paired model-comparison confidence intervals include zero. Numerical rankings should not be read as established superiority or as calibration against complete relevance information.

- `src/`: loaders, fixed retrieval, label semantics, features, splits, models, masking, metrics and plotting.
- `configs/progress.yaml`: executed protocol, seeds, grids and scope.
- `outputs/results/run_registry.csv`: actual MLflow run IDs and per-condition metrics.
- `outputs/results/test_predictions.csv`: 40,250 held-out prediction/evaluation rows with IDs and proxies.
- `outputs/results/*_audit.json`, `*_splits.json`, `*_split_labels.csv`: data and split evidence.
- `outputs/tables/baseline.csv`: all fourteen full-reference variants, metrics, query-bootstrap intervals and full run IDs.
- `outputs/tables/masking_summary.csv`: 140 summaries including observed and reference-scored Brier.
- `outputs/tables/paired_comparisons.csv`: paired Brier differences with full source run IDs.
- `outputs/tables/preferred_model_by_mask.csv`: descriptive raw-model order changes and margins.
- `outputs/results/verification.json`: saved metrics versus predictions/MLflow, core source hash and clean-reproduction comparison.
- `outputs/results/paper_numeric_manifest.json`: exact source values rendered in numerical LaTeX macros.
- `outputs/figures/`: vector PDF figures and PNG previews.
- `paper/`: IEEE source, bibliography, generated tables/macros and compiled PDF.
- `mlflow.db`, `outputs/mlartifacts/`: complete local tracking state; distributed as the separate tracking archive, excluded from Git.

The reported run IDs refer to the packaged original execution. Rerunning generates new IDs and updates the CSV files; numerical results are deterministic in the locked environment. A separate clean run rebuilt both indexes and reproduced all 644 condition metrics exactly, with identical ranking and prediction hashes, split files and feature files. Runtime and run IDs are expected to differ. The audit checks actual MLflow metrics, not only the report CSV.

## MLflow

From a complete local workspace, after extracting the tracking archive if needed:

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` locally. If the workspace was moved, first run:

```bash
uv run python scripts/relocate_tracking.py
```

That helper rewrites only experiment/run artifact-location prefixes in this project's SQLite database, pointing to the accompanying `outputs/mlartifacts` directory. It does not change metrics, parameters, run IDs or artifact contents. The supplied tracking archive preserves original run evidence, parameters, metrics and scientific artifacts; the registry and summary CSVs are sufficient to inspect results without launching the UI.

## Limitations and remaining experiments

These experiments use positive-only reference qrels, a single split and one lexical retriever. Random deletion audits known-link sensitivity; it cannot estimate the relevance of originally unjudged documents. The held-out samples are small. Calibration assumes access to a fixed reference subset. Dense MiniLM retrieval, overlap-feature ablation, rank-biased masking, additional seeds, matched TREC-COVID Complete diagnostics, grade-2-only sensitivity, paired ambiguity bounds and risk–coverage analysis are unfinished. No result is claimed for them. Raw datasets and caches are not redistributed in the submission ZIP or Git repository; download them from their sources under the original terms. SciFact annotations/abstracts have distinct terms; NFCorpus redistribution licensing was not resolved, so its corpus is also excluded.

## Repository and submission

The complete research source is published at [github.com/KEIYINC/aie683-retrieval-failure-audit](https://github.com/KEIYINC/aie683-retrieval-failure-audit). The repository preserves the source history. Clone the public repository to reproduce the study:

```bash
git clone https://github.com/KEIYINC/aie683-retrieval-failure-audit.git
cd aie683-retrieval-failure-audit
```

Then follow the setup and execution commands above. The repository includes the paper sources, tests, checked results and environment lock file; the separate tracking archive preserves the original run parameters, metrics and scientific artifacts.

The portal was inspected read-only and accepts one ZIP up to 100 MB. No university submission was performed. The progress component is a draft plus baseline results and a code-repository link; the instructor's in-class final-paper target is 5–6 focused pages, while this progress report is a shorter draft with preliminary results. The submission ZIP contains the report PDF, a short README, a `research_code/` folder with the complete code, lock file, tests, configuration, paper sources and checked results, and the original MLflow tracking archive. The included source matches the Git commit named in the package README and is also available in this repository. Local copies of the previous delivery and preparation notes are kept in the ignored `archive/` directory.

AI tools assisted with code development and verification, and with drafting and rephrasing sentences in the report. The author remains responsible for the submitted work.
