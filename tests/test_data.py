import json

import pytest

from src.data import load_dataset


def write_dataset(path, *, corpus=None, queries=None, rows=None):
    corpus = corpus if corpus is not None else [
        {"_id": "001", "title": "Title one", "text": "Document one"},
        {"_id": "d02", "title": "Title two", "text": "Document two"},
        {"_id": "d03", "title": "Title three", "text": "Document three"},
        {"_id": "d04", "title": "Title four", "text": "Document four"},
        {"_id": "d05", "title": "Title five", "text": "Document five"},
    ]
    queries = queries if queries is not None else [
        {"_id": "0007", "text": "A scientific query"},
        {"_id": "train-only", "text": "Excluded query"},
    ]
    rows = rows if rows is not None else ["0007\t001\t1", "0007\td02\t0"]
    (path / "qrels").mkdir(parents=True)
    (path / "corpus.jsonl").write_text("".join(json.dumps(row) + "\n" for row in corpus))
    (path / "queries.jsonl").write_text("".join(json.dumps(row) + "\n" for row in queries))
    (path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n" + "\n".join(rows) + "\n")


def test_loader_preserves_ids_and_uses_only_official_test_query_ids(tmp_path):
    write_dataset(tmp_path)
    corpus, queries, qrels, audit = load_dataset(tmp_path)
    assert set(corpus) == {"001", "d02", "d03", "d04", "d05"}
    assert queries == {"0007": "A scientific query"}
    assert qrels == {"0007": {"001": 1, "d02": 0}}
    assert isinstance(audit, dict)


@pytest.mark.parametrize("rows", [["0007\tnonexistent\t1"], ["bad-query\t001\t1"]])
def test_loader_rejects_dangling_qrel_references(tmp_path, rows):
    write_dataset(tmp_path, rows=rows)
    with pytest.raises(ValueError):
        load_dataset(tmp_path)


def test_duplicate_document_ids_cannot_silently_overwrite_text(tmp_path):
    write_dataset(tmp_path, corpus=[{"_id": "001", "text": "first"}, {"_id": "001", "text": "second"}])
    with pytest.raises(ValueError):
        load_dataset(tmp_path)


def test_conflicting_qrel_duplicates_cannot_silently_overwrite_grade(tmp_path):
    write_dataset(tmp_path, rows=["0007\t001\t1", "0007\t001\t0"])
    with pytest.raises(ValueError):
        load_dataset(tmp_path)
