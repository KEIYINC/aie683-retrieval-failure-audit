"""Masking hides evidence, not the ranking or the underlying grade."""
from copy import deepcopy

import pytest

from src.masking import mask_qrels
from src.labels import outcomes


def fixture_qrels():
    return {f"q{q}": {f"d{d}": d % 3 for d in range(25)} for q in range(8)}


def test_full_retention_preserves_all_assessments_without_mutation():
    qrels = fixture_qrels()
    before = deepcopy(qrels)
    observed = mask_qrels(qrels, 1.0, 42)
    assert observed == before
    assert qrels == before


def test_nested_masks_have_unchanged_grades_and_keep_query_keys():
    qrels = fixture_qrels()
    before = deepcopy(qrels)
    previous = mask_qrels(qrels, 1.0, 42)
    for retention in (0.75, 0.5, 0.25, 0.0):
        observed = mask_qrels(qrels, retention, 42)
        assert set(observed) == set(qrels)
        for qid, docs in observed.items():
            assert set(docs).issubset(previous[qid])
            assert all(grade == qrels[qid][did] for did, grade in docs.items())
        previous = observed
    assert all(not docs for docs in previous.values())
    assert qrels == before


def test_seed_reproduces_the_same_assignment_and_other_seeds_differ():
    qrels = fixture_qrels()
    assert mask_qrels(qrels, 0.5, 42) == mask_qrels(qrels, 0.5, 42)
    assert mask_qrels(qrels, 0.5, 42) != mask_qrels(qrels, 0.5, 43)


def test_nested_positive_link_loss_cannot_create_new_observed_hits():
    docs = [f"d{i}" for i in range(5)]
    qrels = {f"q{i}": {docs[i % 5]: 1, "outside-top-five": 2} for i in range(100)}
    previous_failure = {qid: outcomes(docs, qr)[0] for qid, qr in qrels.items()}
    for retention in (.75, .5, .25):
        masked = mask_qrels(qrels, retention, 42)
        current_failure = {qid: outcomes(docs, qr)[0] for qid, qr in masked.items()}
        assert all(current_failure[qid] >= previous_failure[qid] for qid in qrels)
        previous_failure = current_failure


@pytest.mark.parametrize("retention", [-0.1, 1.1])
def test_invalid_retention_is_rejected(retention):
    with pytest.raises(ValueError):
        mask_qrels(fixture_qrels(), retention, 42)
