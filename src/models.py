import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FAMILIES = ["constant", "dispersion", "logistic", "hist_gb"]


def candidates(family):
    if family == "constant":
        return [{}]
    if family == "dispersion":
        return [{"C": 1.0}]
    if family == "logistic":
        return [{"C": c} for c in [0.1, 1.0, 10.0]]
    if family == "hist_gb":
        return [{"max_leaf_nodes": l, "min_samples_leaf": n} for l in [3, 7] for n in [10, 20]]
    raise ValueError(family)


def columns(X, family):
    return X[["score_std5"]] if family == "dispersion" else X


def fit_model(family, params, X, y, seed=42):
    if family == "constant" or len(np.unique(y)) == 1:
        model = DummyClassifier(strategy="prior")
    elif family in ["dispersion", "logistic"]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=2000, random_state=seed))
    else:
        model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, l2_regularization=1.0,
                                               early_stopping=False, random_state=seed, **params)
    model.fit(columns(X, family), y)
    return model


def predict(model, family, X):
    proba = model.predict_proba(columns(X, family))
    classes = list(model.classes_)
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(y, p):
    counts = np.bincount(y, minlength=2)
    if min(counts) < 5 or np.ptp(p) < 1e-12:
        return None
    return LogisticRegression(C=1e6, max_iter=2000, random_state=42).fit(logit(p), y)
