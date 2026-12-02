import numpy as np
import pytest

from src.evaluation import brier_bounds, metrics


def test_brier_matches_manual_binary_example():
    result = metrics(np.array([0, 1, 1, 0]), np.array([0.1, 0.8, 0.4, 0.7]))
    assert result["brier"] == pytest.approx((0.01 + 0.04 + 0.36 + 0.49) / 4)
    assert result["n"] == 4
    assert result["n_failures"] == 2
    assert 0 <= result["auroc"] <= 1
    assert 0 <= result["ap"] <= 1


@pytest.mark.parametrize("label", [0, 1])
def test_one_class_metrics_do_not_fabricate_discrimination(label):
    result = metrics(np.array([label] * 4), np.array([0.2, 0.3, 0.4, 0.5]))
    assert result["auroc"] is None
    assert result["ap"] is None
    assert np.isfinite(result["brier"])


@pytest.mark.parametrize("p", [[0.1, np.nan], [0.1, np.inf], [-0.1, 0.3], [1.1, 0.3]])
def test_invalid_probability_is_rejected(p):
    with pytest.raises(ValueError):
        metrics(np.array([0, 1]), np.array(p))


def test_outcome_ambiguity_bounds_include_exact_confirmed_losses():
    # Hit: 0.2^2; failure: (1-0.8)^2; unresolved: [0.3^2, 0.7^2].
    low, high = brier_bounds(np.array([0.2, 0.8, 0.3]), ["hit", "failure", "unresolved"])
    assert low == pytest.approx((0.04 + 0.04 + 0.09) / 3)
    assert high == pytest.approx((0.04 + 0.04 + 0.49) / 3)


def test_fully_confirmed_bounds_collapse_to_observed_brier():
    p = np.array([0.2, 0.8, 0.4])
    low, high = brier_bounds(p, ["hit", "failure", "hit"])
    exact = metrics(np.array([0, 1, 0]), p)["brier"]
    assert low == pytest.approx(exact)
    assert high == pytest.approx(exact)
