"""Judged negatives and absent judgments must remain distinguishable."""
import pytest

from src.labels import outcomes


DOCS = ["d1", "d2", "d3", "d4", "d5"]


def test_one_positive_is_a_confirmed_hit_despite_unknown_documents():
    assert outcomes(DOCS, {"d3": 1}) == (0, "hit")


def test_graded_positive_also_confirms_hit():
    assert outcomes(DOCS, {"d1": 0, "d4": 2}) == (0, "hit")


def test_only_five_explicit_negatives_confirm_failure():
    assert outcomes(DOCS, dict.fromkeys(DOCS, 0)) == (1, "failure")


def test_four_negatives_and_one_missing_remain_unresolved():
    assert outcomes(DOCS, dict.fromkeys(DOCS[:4], 0)) == (1, "unresolved")


def test_no_judgments_does_not_confirm_failure():
    assert outcomes(DOCS, {}) == (1, "unresolved")


def test_positive_below_cutoff_does_not_confirm_top_five_hit():
    assert outcomes(DOCS + ["d6"], {"d6": 1}) == (1, "unresolved")


def test_short_ranking_is_rejected_instead_of_confirming_failure():
    with pytest.raises(ValueError):
        outcomes(DOCS[:4], dict.fromkeys(DOCS[:4], 0))
