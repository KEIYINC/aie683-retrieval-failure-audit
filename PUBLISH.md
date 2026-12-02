# Published research repository

The complete research code is public at [github.com/KEIYINC/aie683-retrieval-failure-audit](https://github.com/KEIYINC/aie683-retrieval-failure-audit). The source, locked environment, tests, lightweight experimental outputs and report sources are available there. The original MLflow tracking database and artifacts are supplied separately in the delivery package.

Clone the repository to inspect or reproduce the study:

```bash
git clone https://github.com/KEIYINC/aie683-retrieval-failure-audit.git
cd aie683-retrieval-failure-audit
```

Follow `README.md` for environment setup, dataset preparation, experiments and paper compilation. After making a reviewed change in an authenticated local checkout, update the existing repository:

```bash
git status --short
git diff
git add <reviewed-files>
git commit -m "Describe the research update"
git push origin main
```

Do not create a second repository for updates. Recompile the PDF and rebuild the delivery ZIP after changing the report or reported evidence. University-portal submission remains a separate action and has not been performed.

The tracked content excludes raw data, caches, the Python environment, SQLite tracking state and local MLflow artifact directories. Inspect `git ls-files` before publishing further changes. Lightweight CSV evidence contains benchmark query/document IDs, model probabilities and experiment metadata, without corpus documents or credentials.
