# Recovery and consistency findings

## Reference provenance

The current project contains two three-page proposal PDFs. `AIE683_Research_Proposal_Keiyinci_FINAL.pdf` (SHA-256 `89a5000114b0e090f6f2c1c3c85692d38db8c824d214a69fca0dafcf45ddb073`) is the reference explicitly identified in the latest ChatGPT Hakan Hoca exchange. Its PDF creation timestamp is 2026-10-29 12:00:18 UTC. The other current PDF (`AIE683_Proposal.pdf`, created 12:55:51 UTC) differs only in affiliation phrasing and AI disclosure, with identical scientific methodology and bibliography. FINAL says Graduate Program in Artificial Intelligence and explicitly states that no experimental results are claimed.

A third, later package exists in Downloads: `/Users/macbook/Downloads/AIE683_Research_Proposal_Umut_Eren_Keiyinci.zip`, containing only the same-named PDF. The PDF was created 2026-10-29 16:04:34 UTC; ZIP member timestamp 16:06:56. SHA-256 of PDF: `e6d2ef748f3ff0155aa61445af10795ac8022853921ea6063085c8d04284b4fa`. It rewrites the prose but preserves the same topic, methods, datasets, masks, split ratios, metrics and bibliography. This is local evidence of a later submission-ready package, but no receipt or upload confirmation proves which version was submitted. Do not call either PDF the verified submitted version.

No proposal LaTeX source found in targeted searches of Desktop, Downloads, Documents/Codex. No existing research experiments found. Existing AIE683 course checkout and MLflow databases under Documents/Codex concern HW1, not this research study. `.teslim-notlari-arsiv` contains unrelated AIE636/TWMR coursework and should remain untouched.

## Exact proposal decisions

- Fixed top-5 retrieval, distinguish confirmed hit, confirmed failure (all five explicitly negative), unresolved (no hit, >=1 unjudged).
- Scientific target: effect of qrel incompleteness on downstream query-level failure probabilities, discrimination, calibration, model ranking.
- SciFact and NFCorpus from BEIR; matching NIST TREC-COVID Complete Round-5 corpus/cumulative qrels external and untuned. COVID grades 1 and 2 relevant; grade 2-only sensitivity.
- BM25 and frozen all-MiniLM-L6-v2 proposed; rankings cached before masking. Query length, score statistics/gaps, normalized clarity/dispersion, optional sparse-dense overlap; no judgment-derived predictive features.
- Constant training prevalence, score-dispersion, regularized logistic regression, histogram gradient boosting. Raw and validation sigmoid calibration proposed.
- Within each SciFact/NFCorpus benchmark test query pool, fixed query-disjoint 60/20/20; mask after split. Model choice/calibration on validation only. Held-out scored under prespecified protocols.
- Retention 1/.75/.50/.25, independent Bernoulli per existing judgment; recorded repeated seeds. Second rank-biased mechanism only depends on rank. Distinct train-only, evaluation-only, both settings.
- Primary Brier and preferred-model changes; secondary AUROC, failure-class AP, reliability/risk-coverage. Undefined AUROC reported honestly. 95% query-level paired bootstrap, repeated masks not independent samples.
- Ambiguity Brier bounds: unresolved min/max of p^2 and (1-p)^2; exact loss for verified outcome. Bounds overlap precludes definitive ranking; proposal discusses applying this to TREC-COVID, while extension to positive-only benchmarks is mathematically valid if documented.
- Target ECIR workshop/student research track; AI disclosure must reflect new substantive coding/writing assistance.

## Recovered data

SciFact intact in `/Users/macbook/aie683-research/data/scifact/`; ZIP in parent data folder. 5,183 corpus documents, 1,109 query strings. Official test qrels have 300 queries and 339 positive pairs; train qrels have 809 queries and 919 positive pairs. Train/test query sets disjoint. All qrel references exist. No duplicate IDs, duplicate qrel pairs, empty query text, empty combined title+text, or explicit grade-zero judgments observed. Use 300 benchmark test queries for proposal-consistent 180/60/60 split; do not mistake 1,109 queries in the file for the benchmark test pool.

No NFCorpus or TREC-COVID dataset found in targeted local searches. Dataset audit including exact source-file hashes saved to `scifact_recovery_audit.json`.
