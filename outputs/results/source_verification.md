# Source and submission verification

Verified 2 December 2026. The full text was extracted from both local proposal PDFs with pypdf. Their research question, masking design, splits and references agree. The FINAL PDF says “Graduate Program in Artificial Intelligence” and its disclosure explicitly says no experimental results are claimed; the other PDF says “M.Sc. Program in Artificial Intelligence” and has an older disclosure. Use FINAL as the working proposal, consistent with the parent agent's ChatGPT “Hakan Hoca” evidence; local filenames alone do not prove actual submission.

## Course and submission

- Official project README: https://github.com/hemekci/AIE683-Machine-Learning/blob/main/project/README.md . Progress report: draft with Introduction, Related Work and Method written, baseline results under leakage-free validation, and code repository link. Due 3 December, 23:59 Türkiye, worth 15%. Final paper's 6–8-page requirement is a distinct component; do not silently impose it on progress report.
- Syllabus: https://github.com/hemekci/AIE683-Machine-Learning/blob/main/syllabus.md . AI assistants are allowed but each submission must describe their use.
- Submission portal read only: https://yunus.hacettepe.edu.tr/~hakanemekci/submit/ . One ZIP up to 100 MB; course and student number first, then assignment and file. Receipt follows completed upload, resubmission allowed until close, latest counts. No submission was attempted. No public progress-report-specific internal ZIP naming specification appears before identification. Safe package: PDF + sources + lightweight code/results/README, no corpus/cache/environment.

## Bibliography and supported claims

`references.bib` contains 15 sources from the original proposal, 13 conference/journal sources plus 2 arXiv versions. All titles and author lists were inspected on primary publisher/author/institution sources. DOIs are those matched to the publication; the few inaccessible publisher pages are specifically noted below. Do not count the two arXiv entries as peer reviewed.

| Key | Primary evidence | Claim supported and boundary |
|---|---|---|
| cronen2002 | https://doi.org/10.1145/564376.564429 ; https://ciir-publications.cs.umass.edu/search_authors_results.php?fname=Steve&id=2031&lname=Cronen-Townsend | Clarity uses relative entropy between query and collection language models and predicts query performance without relevance evidence. ACM gives author as Steve, institution index sometimes Stephen; use Steve. |
| cummins2011 | https://www.dcs.gla.ac.uk/~ronanc/papers/cumminsSIGIR11.pdf ; https://research.universityofgalway.ie/en/publications/improved-query-performance-prediction-using-standard-deviation/ | Variable-length ranked-list standard deviation predictor, SIGIR 2011 pp.1089–1090, DOI 10.1145/2009916.2010063. A fixed top-five standard-deviation logistic model is inspired by this work, not an exact implementation. |
| faggioli2023 | https://link.springer.com/chapter/10.1007/978-3-031-28244-7_15 ; https://www.dei.unipd.it/~ferro/papers/2023/ECIR2023-FFMCFP.pdf | Investigates 19 QPPs over sparse and BERT retrieval; existing QPPs weaker on neural IR in studied settings. Do not generalize to all future dense systems. |
| chifu2026 | https://perso.math.univ-toulouse.fr/dejean/recherche/publications/ ; https://arxiv.org/abs/2504.01101 | Author's publication list verifies TOIS 44(6), article148 pp.1–28, DOI 10.1145/3774427, issue year 2026; early online versions dated 2025 also exist. Final journal author order has Garouani before Mothe, unlike arXiv. Direct ACM article failed to load. Preprint abstract supports variability across collections/rankers and limited utility for selective processing. |
| vesely2026 | https://arxiv.org/abs/2609.11646 | Verified three authors Veselý, Průšek, Franc. Retrieval sufficiency with score-distribution, query-surface and global features. Cite as September 2026 arXiv version: page now mentions TSD 2026 with Springer 2027 issue; avoid future publication claims. Domain generalization is a limitation. It does not isolate missing qrel effects. |
| ganguly2022 | https://derekgreene.com/papers/ganguly22qpp.pdf ; https://arxiv.org/abs/2202.06306 | Retrieval metrics, cutoffs and other evaluation choices can change absolute QPP results and system rankings. DOI 10.1007/978-3-030-99736-6_15 and pp.215–229 match proposal; Springer chapter was inaccessible. |
| prakash2021 | https://doi.org/10.1145/3404835.3463106 ; https://ciir-publications.cs.umass.edu/getpdf.php?id=1429 | Missing relevance labels cause false-negative sampling during dense retriever training; RANCE estimates sampling distribution with a more completely assessed validation set. Our experiment instead fixes retriever and changes downstream failure labels. |
| buckley2004 | https://www.nist.gov/publications/retrieval-evaluation-incomplete-information ; https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=150469 | Introduces robust incomplete-judgment evaluation (bpref); standard measures sensitive to substantial incompleteness. NIST author page/full PDF inspected. DOI 10.1145/1008992.1009000 matches original proposal and publisher linkage, but direct ACM article inaccessible. |
| yilmaz2006 | https://doi.org/10.1145/1183614.1183633 ; https://www-nlpir.nist.gov/projects/tv2006/infAP.html | Three AP estimates for incomplete/imperfect judgments, CIKM2006 pp.102–111. Estimating retrieval AP is distinct from calibration of a supervised query-level binary outcome. |
| sakai2007 | https://www.sigir.org/sigir2007/papers.html ; https://w-rdb.waseda.jp/html/100001248_en.html?k=2022 | Official SIGIR accepted list verifies paper; author institutional abstract describes Q, nDCG, AP applied to condensed ranked lists and graded relevance robustness. DOI10.1145/1277741.1277756 pp.71–78 match proposal; direct ACM page inaccessible. |
| thakur2021 | https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html | BEIR benchmark source and exact five authors. The benchmark supports heterogeneous zero-shot retrieval evaluation; actual used dataset counts must come from loader audit. |
| wadden2020 | https://aclanthology.org/2020.emnlp-main.609/ | SciFact claims and evidence abstracts for scientific claim verification; EMNLP2020 pp.7534–7550, DOI10.18653/v1/2020.emnlp-main.609. BEIR retrieval conversion's 300 test queries differs from full original SciFact task. |
| boteva2016 | https://link.springer.com/chapter/10.1007/978-3-319-30671-1_58 ; https://www.cl.uni-heidelberg.de/~sokolov/pubs/boteva16full.pdf | Medical retrieval corpus links lay NutritionFacts text to PubMed articles at 3 relevance levels. ECIR2016 pp.716–722. Source's second author is Demian Gholipour (some indexes append Ghalandari). Relevant links are not exhaustive explicit negatives. |
| roberts2021 | https://dmice.ohsu.edu/hersh/jbmi-21-roberts.pdf ; https://ir.nist.gov/trec-covid/data.html | JBI121:103865 DOI10.1016/j.jbi.2021.103865. NIST Complete means July16/Round5 corpus +50 topics+reconciled cumulative judgments. Explicit grade0 differs from absent qrel. Do not mix BEIR subset with Complete qrels. |
| guo2017 | https://proceedings.mlr.press/v70/guo17a.html | Modern neural networks can be miscalibrated; paper evaluates post-hoc calibration including temperature scaling. This is not the original citation for Platt scaling and does not establish that calibration will improve these small binary datasets. |

## Focused research positioning

Use approximately this logical progression, not a list of author summaries: QPP estimates query effectiveness from signals available at retrieval time; score dispersion motivates a simple probability baseline. Neural and cross-collection QPP studies show ranker and collection dependence, while Ganguly et al. show that evaluation choices can change QPP rankings. bpref, inferred AP and condensed-list measures already address incomplete retrieval evaluation; Prakash et al. address missing labels during retriever learning. The present controlled audit holds retrieval fixed and measures how qrel availability changes binary failure-proxy discrimination, probability loss and apparent model ranking. It does not introduce the missing-judgment problem or a new retrieval architecture. Guo et al. motivates distinguishing confidence from correctness, but Brier score must always be interpreted against the actual proxy used.

Do not claim ours is the first study without a systematic literature review. Use 'This progress study isolates...' and state executed scope.

## Method cautions for the writer

- Positive-only qrels support confirmed hits and unresolved queries, not confirmed failures.
- A proxy label of one is an absence of observed hits; it is not a verified failed retrieval.
- Missingness simulation removes known judgments; it does not reveal relevance of originally unjudged documents.
- Random repeated masks on the same held-out queries are paired conditions, not independent new test samples.
- Outcome-ambiguity Brier bounds are not bootstrap confidence intervals. Bounds overlap alone is not a paired dominance test.
- If calibration uses the same validation set as model selection, it remains test-free but may be optimistic/unstable; report split size and the exact fitting sequence.
- Keep AI disclosure accurate: implementation, experiment execution, debugging, source checks and substantive drafting were assisted, not merely minor proofreading.

## In-class scope clarification

On 2 December 2026, the author reported an in-class instruction that the final research paper should be a focused, publishable 5–6-page study. This supplied expectation guides the current scope. The published general README separately states 6–8 pages excluding references; it does not specify a progress-report cap. The revised progress draft uses four pages including references.
