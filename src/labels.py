def outcomes(doc_ids, qrels_for_query, k=5):
    if len(doc_ids) < k or k <= 0 or len(set(doc_ids[:k])) != k:
        raise ValueError("Need k distinct ranked documents")
    grades = [qrels_for_query.get(d) for d in doc_ids[:k]]
    if any(g is not None and g > 0 for g in grades):
        return 0, "hit"
    if all(g == 0 for g in grades):
        return 1, "failure"
    return 1, "unresolved"


def label_queries(query_ids, rankings, qrels):
    import numpy as np
    results = [outcomes(rankings[q]["doc_ids"], qrels.get(q, {})) for q in query_ids]
    return np.array([r[0] for r in results], dtype=int), np.array([r[1] for r in results])
