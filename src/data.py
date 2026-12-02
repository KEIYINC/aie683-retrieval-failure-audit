"""Strict BEIR readers. Only queries in qrels/test.tsv enter this study."""
import csv
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _jsonl(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = str(row["_id"])
            if key in rows:
                raise ValueError(f"Duplicate ID {key} in {path.name}")
            rows[key] = row
    return rows


def load_dataset(path):
    path = Path(path)
    corpus = _jsonl(path / "corpus.jsonl")
    query_rows = _jsonl(path / "queries.jsonl")
    qrels = {}
    with open(path / "qrels/test.tsv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid, did = str(row["query-id"]), str(row["corpus-id"])
            grade = int(row["score"])
            if grade < 0 or qid not in query_rows or did not in corpus:
                raise ValueError(f"Invalid qrel reference/grade: {qid}, {did}, {grade}")
            judged = qrels.setdefault(qid, {})
            if did in judged:
                raise ValueError(f"Duplicate qrel {qid}, {did}")
            judged[did] = grade
    if not qrels or len(corpus) < 5:
        raise ValueError("Need qrels and at least five documents")
    queries = {q: query_rows[q]["text"] for q in sorted(qrels)}
    if any(not text.strip() for text in queries.values()):
        raise ValueError("Empty query")
    empty_docs = sum(not (r.get("title", "") + " " + r.get("text", "")).strip()
                     for r in corpus.values())
    if empty_docs:
        raise ValueError(f"{empty_docs} documents have no usable text")
    audit = {
        "documents": len(corpus), "query_strings_in_file": len(query_rows),
        "queries": len(queries), "positive_qrels": sum(g > 0 for ds in qrels.values() for g in ds.values()),
        "negative_qrels": sum(g == 0 for ds in qrels.values() for g in ds.values()),
        "qrels": sum(map(len, qrels.values())), "empty_documents": empty_docs,
        "duplicate_ids": 0, "duplicate_qrels": 0, "invalid_references": 0,
        "split_source": "BEIR official qrels/test.tsv; internally split for prediction",
        "checksums": {p: sha256_file(path / p) for p in
                      ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")},
    }
    audit["dataset_hash"] = hashlib.sha256(json.dumps(audit["checksums"], sort_keys=True).encode()).hexdigest()
    return corpus, queries, qrels, audit
