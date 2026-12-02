from itertools import combinations

import numpy as np

from src.splits import make_splits


def test_query_disjoint_splits_cover_every_query_once():
    qids = [f"q{i:03d}" for i in range(300)]
    y = np.array([i % 3 == 0 for i in range(300)], dtype=int)
    split = make_splits(qids, y, seed=42)
    assert set(split) == {"train", "tune", "cal", "test"}
    assert {key: len(ids) for key, ids in split.items()} == {"train": 180, "tune": 30, "cal": 30, "test": 60}
    for left, right in combinations(split, 2):
        assert set(split[left]).isdisjoint(split[right])
    assert set().union(*[set(ids) for ids in split.values()]) == set(qids)
    assert sum(map(len, split.values())) == len(qids)


def test_fixed_seed_reproduces_query_assignments():
    qids = [str(i) for i in range(300)]
    y = np.array([i % 4 == 0 for i in range(300)], dtype=int)
    assert make_splits(qids, y, seed=42) == make_splits(qids, y, seed=42)
    assert make_splits(qids, y, seed=42) != make_splits(qids, y, seed=43)


def test_single_class_query_pool_still_keeps_queries_disjoint():
    qids = [str(i) for i in range(300)]
    split = make_splits(qids, np.zeros(300, dtype=int), seed=42)
    assert sum(map(len, split.values())) == 300
    for left, right in combinations(split, 2):
        assert set(split[left]).isdisjoint(split[right])
