# Independent scientific audit of executed progress experiments

Audit scope: inspected `scripts/run_progress_experiments.py`, all substantive `src/*.py`, configuration, dataset/run audits, all 40,250 prediction rows, all 644 run-registry rows, and MLflow SQLite latest metrics. No duplicate experiments were run and no implementation files were modified.

## Verdict

No material leakage or label-semantics error found. The evidence supports a controlled sensitivity audit of proxy-based failure prediction, not validated prediction of true retrieval failures. Both datasets have zero confirmed failures. Reference numerical rankings are uncertain on the 60/65-query held-out samples. Random deletion makes the prevalence manipulation unsurprising; the useful audit findings concern probability-metric distortion, unstable apparent model selection, and unidentifiable true outcomes.

## Protocol verified against implementation

Only BEIR official test query pools enter: SciFact 300 and NFCorpus 323. Internal splits are SciFact180train/30tuning/30calibration/60test; NFCorpus193/32/33/65. Query IDs are separated before masking. Reference proxy stratification is used. Tuning selects Brier-minimizing hyperparameters once at full reference availability; choices are saved before held-out metrics. Feature preprocessing fits on training data. Features use only query strings and fixed ranking scores. Four raw families and three additional calibrated variants are evaluated. Calibration fits disjoint reference-label calibration queries; the minimum five examples/class rule is satisfied (SciFact23/7; NFC21/12).

Nested Bernoulli masks traverse sorted original qrel pairs, do not consult relevance grade, preserve retained grades, and never alter rankings. Seeds42–46 and retention1/.75/.5/.25 are recorded. `eval_only` reuses the exact full-reference prediction arrays/hashes. `train_only` refits on masked training labels and evaluates full-reference test proxies. `both` changes training and test labels. Tuning/calibration labels remain unmasked in every condition. Thus `both` must not be described as hiding all labels throughout the entire learning pipeline.

`mask_audit.csv` measures all-benchmark counterfactual prevalence across300/323 queries, whereas held-out model performance uses60/65 test queries. These are different denominators. A plot using mask_audit must say that it covers the entire benchmark pool.

## Numerical consistency independently verified

All644 unique MLflow run statuses are FINISHED. Every registry Brier equals the mean squared error recomputed from that run's saved query predictions to tolerance1e-12. All available registry Brier/AUROC/AP/ECE/count/prevalence/mean-prediction/reference-Brier/bound values match SQLite latest metrics to1e-12. All evaluation-only prediction hashes match their corresponding reference model.

There are322 model-condition evaluation runs per dataset:7 variants times(1 reference+5seeds*3maskedretentionlevels*3stages). These are not644 independently fitted models: evaluation-only and paired train-only/both conditions reuse predictions/fits.

Reference raw Brier:

|Dataset|Constant|Dispersion|Logistic|HistGB|Held-out N/proxy failures|
|---|---:|---:|---:|---:|---|
|SciFact|0.187531|0.142551|0.142998|0.127888|60/15|
|NFCorpus|0.236727|0.237915|0.199744|0.222583|65/25|

Logistic reference AUROC/AP: SciFact0.828148/0.670820; NFCorpus0.722000/0.684952. HistGB: SciFact0.808889/0.689301; NFCorpus0.661500/0.589203. Constant AP equals the held-out proxy prevalence,0.25/0.384615.

All-pool reference proxy prevalence is74/300=0.246667(SciFact) and122/323=0.377709(NFCorpus); at25%retention it averages0.798000 and0.713313 over five masks. The corresponding held-out25% means are0.813333 and0.692308. Do not interchange these values.

Evaluation-only25% raw Brier averages:

|Dataset|Constant|Dispersion|Logistic|HistGB|
|---|---:|---:|---:|---:|
|SciFact|0.475457|0.472830|0.458466|0.485211|
|NFCorpus|0.311657|0.326811|0.312562|0.318693|

The mean raw winner changes from HistGB to Logistic on SciFact and Logistic to Constant on NFCorpus. However, SciFact25% per-seed winners are Logistic3/5 and Constant2/5; NFCorpus winners are Logistic2/5, Constant2/5, HistGB1/5. These support ranking sensitivity, not reliable superiority under masking.

## Independent paired uncertainty calculations

Saved in `independent_bootstrap_audit.json`. Query losses are averaged across masks first, then the same query bootstrap indices are used for compared models. Intervals are percentile95%,2,000resamples,seed42,conditional on these five masks and fitted models. They do not include retraining/split uncertainty or uncertainty over every possible judgment-loss mechanism.

Reference Logistic−Constant Brier:

- SciFact−0.044533[−0.099837,0.008678].
- NFCorpus−0.036983[−0.086388,0.006661].

Reference HistGB−Logistic Brier:

- SciFact−0.015110[−0.049901,0.020741].
- NFCorpus+0.022839[−0.005884,0.056801].

All reference raw pairwise comparisons against constant and HistGB-versus-Logistic contain zero. Avoid claims of statistically established model superiority.

Evaluation-only25% Logistic Brier change relative to its own unchanged reference predictions:

- SciFact+0.315468[0.235624,0.395880].
- NFCorpus+0.112818[0.067706,0.163048].

The large proxy metric shifts are much clearer than differences between predictive models. They do not show degradation of the unchanged retrieval system or changed true relevance.

## Judgment-aware bounds

Implemented bounds correctly use exact loss for confirmed hit/failure and min/max ofp²,(1−p)² for unresolved. These are logical outcome-ambiguity bounds, not bootstrap intervals. They rely on positive judgments being valid, while allowing every unresolved query either binary outcome. Reference raw model intervals overlap in both datasets. Such overlap supplies no certificate of a definitive true-failure ordering; it should not be described as a statistical test.

## Minor provenance/configuration observations

The recorded `code_hash` hashes only `src/*.py`, excluding the experiment runner. It should be labeled as a source-module hash, with an additional runner/config/complete-code manifest retained. The current BM25 and calibration defaults match the configuration, but some fields are hardcoded in implementation rather than read dynamically (BM25parameters, failure_k, calibration minimum). Reproducing the supplied fixed configuration is valid; generic claims that editing every YAML field controls the experiment would be inaccurate.

A final summary MLflow artifact should preserve generated result tables, bootstrap outputs, figures, and the exact registry. The current runner comment mentions an aggregate artifact run but does not create one itself.

## Remaining limitations for paper

Single prespecified query split; small held-out sample/class counts; five masks; random positive-link loss rather than a realistic human pooling process; reference-positive-only qrels; fixed unmasked calibration labels; BM25only; no frozen dense comparison, rank-biased masks, or matching NIST TREC-COVID Complete external diagnostic. Calibration gains are small and uncertain, and calibration under complete reference access is an explicit secondary protocol rather than evidence that missing judgments have been solved.
