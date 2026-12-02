from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.features import make_features
from src.masking import mask_qrels
from src.retrieval import ranking_hash, retrieve, tokenize


QUERIES = {"q1": "science evidence", "q2": "health nutrition"}
RANKINGS = {
    "q1": {"doc_ids": ["a", "b", "c", "d", "e"], "scores": [10., 8., 5., 3., 1.]},
    "q2": {"doc_ids": ["e", "d", "c", "b", "a"], "scores": [0., 0., 0., 0., 0.]},
}


def test_features_and_fixed_rankings_are_invariant_to_qrel_masking():
    rankings = deepcopy(RANKINGS)
    qrels = {"q1": {"a": 1, "c": 0}, "q2": {"b": 2}}
    before_hash = ranking_hash(rankings)
    before = make_features(QUERIES, rankings)
    for retention in (1., .75, .5, .25):
        masked = mask_qrels(qrels, retention, seed=42)
        assert set(masked) == set(qrels)
        pd.testing.assert_frame_equal(before, make_features(QUERIES, rankings))
        assert ranking_hash(rankings) == before_hash
    assert rankings == RANKINGS
    assert list(before.index) == list(QUERIES)


def test_zero_variance_scores_produce_finite_features():
    features = make_features(QUERIES, RANKINGS)
    assert np.isfinite(features.to_numpy()).all()


@pytest.mark.parametrize("scores", [[1., 2.], [1., 2., 3., 4., np.nan], [1., 2., 3., 4., np.inf]])
def test_malformed_or_nonfinite_score_lists_are_rejected(scores):
    ranks = deepcopy(RANKINGS)
    ranks["q1"]["scores"] = scores
    with pytest.raises(ValueError):
        make_features(QUERIES, ranks)


def small_corpus():
    return {f"d{i}": {"title": f"Title {i}", "text": text} for i, text in enumerate([
        "science evidence claim", "nutrition health food", "science claim study",
        "health clinical nutrition", "evidence study science", "ocean water fish",
    ])}


def test_tokenization_and_retrieval_are_deterministic():
    assert tokenize(" SCIENCE, evidence! ") == tokenize("science evidence")
    assert tokenize("") == []
    corpus = small_corpus()
    a = retrieve(corpus, QUERIES, top_k=5)
    b = retrieve(corpus, QUERIES, top_k=5)
    assert a == b
    assert ranking_hash(a) == ranking_hash(b)
    assert all(len(record["doc_ids"]) == 5 for record in a.values())
    assert all(len(set(record["doc_ids"])) == 5 for record in a.values())


def test_empty_query_does_not_silently_receive_an_arbitrary_ranking():
    with pytest.raises(ValueError):
        retrieve(small_corpus(), {"empty": "   "}, top_k=5)
