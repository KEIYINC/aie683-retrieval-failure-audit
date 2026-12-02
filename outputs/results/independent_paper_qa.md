# Independent paper QA

Reviewed the current 5-page compiled progress_report.pdf (rendered independently with pdftoppm at 1600 pixels), LaTeX, generated numeric macros and tables, baseline.csv, paired_comparisons.csv, proxy_prevalence.csv, findings.json, environment.json, selected_hyperparameters.json, and relevant source-code definitions. No blocking scientific, citation, numerical or visual issue found.

- All 15 citation keys resolve in BibTeX; claims remain within the verified source scope. Dispersion baseline is correctly distinguished from Cummins's original variable-length method; Guo is used only for calibration motivation.
- Dataset, split and class counts agree with saved audits. Full-retention Brier/AUROC/AP and four quoted paired differences/intervals agree with CSVs. Masking percentages distinguish all-query pools from held-out pools.
- Zero explicit negatives and zero confirmed failures are stated accurately. The reference is consistently called a proxy; ambiguity bounds are distinct from bootstrap intervals. No true-outcome superiority or statistical significance is claimed.
- 644 records are explicitly model-condition evaluations with reused predictions, not 644 independent training fits. Small tuning/calibration/test subsets, fixed split, fixed retriever, fixed calibration labels and random-missingness limitations are explicit.
- PDF pages 1–5 show no clipping/overlap, missing references or broken equations. Tables fit; Figure2 vertical stack and legend are readable at column width. Page numbering appears 1–5. Text includes substantive limitations and exact planned follow-ups.
- No unresolved citation warning or overfull hbox appeared in inspected log. Font substitution warnings remain, but rendered output is legible and no missing glyph was observed.
- Remote repository is honestly described as pending. That course requirement remains a delivery limitation; do not call the code-repository-link requirement fulfilled until an actual remote exists.

Minor precision only, optional: installed tracking package is mlflow-skinny 3.18.0 while prose says MLflow3.18.0. The prose is understandable but naming the exact distribution would match environment.json more literally.
