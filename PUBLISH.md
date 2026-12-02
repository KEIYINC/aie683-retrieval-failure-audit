# Remote repository publication

Remote publication is unfinished. The connected GitHub tool could read the authenticated account but could not create a repository; no accessible destination repository was returned. The browser helper failed to start, and an authenticated `gh` command was unavailable. The source and real local commits are preserved.

After installing and authenticating GitHub CLI, run these commands from this source repository (or clone the supplied Git bundle first):

```bash
gh auth login
gh repo create aie683-retrieval-failure-audit --public --source . --remote origin --push
gh repo view --json url --jq .url
```

The final command returns the actual URL. Add that verified URL to the report's availability statement, recompile the PDF, and rebuild the delivery ZIP. The university expects a code repository link, so the packaged local source alone does not satisfy that formal item. No guessed URL is provided here.

The tracked content excludes raw data, cache, the Python environment, SQLite tracking state and local MLflow artifact directories. Before a push, inspect `git ls-files` and `git status --short`. The lightweight CSV evidence contains benchmark query/document IDs, model probabilities and experiment metadata, without corpus documents or credentials.
