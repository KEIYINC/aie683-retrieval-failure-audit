import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary labels/prediction shape")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probabilities")
    two_classes = len(np.unique(y)) == 2
    bins = np.minimum((p * 5).astype(int), 4)
    ece = sum(np.mean(bins == b) * abs(p[bins == b].mean() - y[bins == b].mean())
              for b in range(5) if np.any(bins == b))
    return {"brier": float(np.mean((p - y) ** 2)),
            "auroc": float(roc_auc_score(y, p)) if two_classes else None,
            "ap": float(average_precision_score(y, p)) if two_classes else None,
            "ece5": float(ece), "n": len(y), "n_failures": int(y.sum()),
            "prevalence": float(y.mean()), "mean_prediction": float(p.mean())}


def brier_bounds(p, states):
    p, states = np.asarray(p, dtype=float), np.asarray(states)
    if p.shape != states.shape or not len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid bounds inputs")
    if not np.isin(states, ["hit", "failure", "unresolved"]).all():
        raise ValueError("Unknown outcome state")
    l0, l1 = p ** 2, (1 - p) ** 2
    fixed = np.where(states == "hit", l0, l1)
    return (float(np.where(states == "unresolved", np.minimum(l0, l1), fixed).mean()),
            float(np.where(states == "unresolved", np.maximum(l0, l1), fixed).mean()))


def bootstrap_mean(values, seed=42, n_boot=2000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.mean(values[rng.integers(len(values), size=(n_boot, len(values)))], axis=1)
    return float(values.mean()), *np.quantile(means, [0.025, 0.975]).tolist()
