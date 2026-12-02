"""Prediction and preprocessing remain valid when masking collapses a class."""
import numpy as np
import pandas as pd
import pytest

from src.models import FAMILIES, candidates, fit_calibrator, fit_model, predict


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("label", [0, 1])
def test_single_class_training_returns_its_training_prevalence(family, label):
    X = pd.DataFrame({"score_std5": np.arange(20, dtype=float), "other": np.ones(20)})
    model = fit_model(family, candidates(family)[0], X, np.full(20, label), seed=42)
    p = predict(model, family, X.iloc[:3])
    np.testing.assert_array_equal(p, np.full(3, label))


def test_held_out_prediction_does_not_refit_training_scaler():
    train = pd.DataFrame({"score_std5": np.arange(20, dtype=float), "other": np.ones(20)})
    model = fit_model("logistic", {"C": 1.0}, train, np.arange(20) % 2)
    scaler = model.named_steps["standardscaler"]
    before = scaler.mean_.copy()
    held_out = pd.DataFrame({"score_std5": [1e9, 2e9], "other": [-1e9, -2e9]})
    assert np.isfinite(predict(model, "logistic", held_out)).all()
    np.testing.assert_allclose(scaler.mean_, train.mean().to_numpy())
    np.testing.assert_array_equal(scaler.mean_, before)


def test_calibration_is_skipped_when_class_support_is_too_small():
    assert fit_calibrator(np.array([0] * 10 + [1] * 4), np.linspace(.1, .9, 14)) is None


def test_constant_predictions_are_not_given_a_spurious_platt_fit():
    assert fit_calibrator(np.array([0] * 6 + [1] * 6), np.full(12, .5)) is None
