from sklearn.model_selection import train_test_split
import numpy as np


def _stratify(y):
    _, counts = np.unique(y, return_counts=True)
    return y if len(counts) == 2 and min(counts) >= 2 else None


def make_splits(qids, y, seed=42):
    qids, y = np.asarray(qids), np.asarray(y)
    if len(qids) != len(y) or len(set(qids)) != len(qids):
        raise ValueError("Invalid query IDs/labels")
    ix = np.arange(len(qids))
    rest, test = train_test_split(ix, test_size=0.2, random_state=seed, stratify=_stratify(y))
    train, val = train_test_split(rest, test_size=0.25, random_state=seed, stratify=_stratify(y[rest]))
    tune, cal = train_test_split(val, test_size=0.5, random_state=seed, stratify=_stratify(y[val]))
    result = {k: sorted(qids[v].tolist()) for k, v in [("train", train), ("tune", tune), ("cal", cal), ("test", test)]}
    assert len(set().union(*map(set, result.values()))) == len(qids)
    return result
