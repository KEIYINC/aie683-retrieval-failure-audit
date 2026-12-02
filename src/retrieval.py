import hashlib
import json
import re
import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve(corpus, queries, top_k=50):
    doc_ids = sorted(corpus)
    if len(doc_ids) < 5 or top_k < 5:
        raise ValueError("At least five ranked documents required")
    tokens = [tokenize(corpus[d].get("title", "") + " " + corpus[d].get("text", "")) for d in doc_ids]
    if not any(tokens):
        raise ValueError("Empty corpus vocabulary")
    index = BM25Okapi(tokens, k1=1.5, b=0.75, epsilon=0.25)
    rankings = {}
    for qid in sorted(queries):
        qt = tokenize(queries[qid])
        if not qt:
            raise ValueError(f"Empty query {qid}")
        scores = np.asarray(index.get_scores(qt), dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite retrieval scores")
        # Stable full sort gives lexicographic document-ID tie breaks.
        order = np.argsort(-scores, kind="stable")[:min(top_k, len(doc_ids))]
        rankings[qid] = {"doc_ids": [doc_ids[i] for i in order], "scores": scores[order].tolist()}
    return rankings


def ranking_hash(rankings):
    return hashlib.sha256(json.dumps(rankings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
