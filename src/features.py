import numpy as np
import pandas as pd
from .retrieval import tokenize

FEATURE_NAMES = ["query_tokens", "query_chars", "score_top1", "score_mean5", "score_std5",
                 "gap12", "gap15", "relative_gap15", "coefficient_variation5",
                 "score_mean50", "score_std50", "softmax_entropy50"]


def make_features(queries, rankings):
    rows = []
    ids = sorted(queries)
    for q in ids:
        if not tokenize(queries[q]):
            raise ValueError("Empty query")
        r = rankings[q]
        scores = np.asarray(r["scores"], dtype=float)
        if scores.ndim != 1 or len(scores) < 5 or len(scores) != len(r["doc_ids"]) or not np.isfinite(scores).all():
            raise ValueError("Invalid or nonfinite ranking scores")
        s = scores[:5]
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        entropy = float(-(weights * np.log(np.maximum(weights, 1e-300))).sum() / np.log(len(scores)))
        rows.append([len(tokenize(queries[q])), len(queries[q]), s[0], s.mean(), s.std(),
                     s[0] - s[1], s[0] - s[4], (s[0] - s[4]) / max(abs(s[0]), 1e-12),
                     s.std() / max(abs(s.mean()), 1e-12), scores.mean(), scores.std(), entropy])
    return pd.DataFrame(rows, columns=FEATURE_NAMES, index=ids)
