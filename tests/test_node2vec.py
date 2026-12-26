"""The C++ walks must follow the formula, and the vectors must find a structure we planted."""

import numpy as np
import pandas as pd
import pytest

from network_intelligence import node2vec as nv


@pytest.fixture(scope="module")
def small():
    pairs = [("a", "b", 5), ("a", "c", 1), ("b", "c", 2), ("b", "d", 3), ("d", "e", 1), ("c", "e", 4)]
    return pd.DataFrame([(o, d) for o, d, n in pairs for _ in range(n)], columns=["origin", "destination"])


@pytest.mark.parametrize(("p", "q"), [(1.0, 1.0), (0.25, 4.0), (4.0, 0.25)])
def test_walks_follow_the_formula(small, p, q):
    _, graph = nv.undirected(small)
    w = graph.toarray()
    walks = nv.random_walks(graph, nv.Settings(p=p, q=q, walks_per_hub=20_000, length=20))
    seen = np.zeros((5, 5, 5))
    np.add.at(seen, (walks[:, :-2].ravel(), walks[:, 1:-1].ravel(), walks[:, 2:].ravel()), 1)
    for t in range(5):
        for v in range(5):
            if w[t, v] == 0:
                assert seen[t, v].sum() == 0
                continue
            alpha = np.where(np.arange(5) == t, 1 / p, np.where(w[t] > 0, 1.0, 1 / q))
            wanted = w[v] * alpha / (w[v] * alpha).sum()
            assert np.abs(seen[t, v] / seen[t, v].sum() - wanted).max() < 0.012


def test_first_step_follows_the_weights(small):
    _, graph = nv.undirected(small)
    walks = nv.random_walks(graph, nv.Settings(walks_per_hub=40_000, length=2))
    share = np.bincount(walks[walks[:, 0] == 0, 1], minlength=5) / 40_000
    assert np.abs(share - graph.toarray()[0] / 6).max() < 0.01


def planted(groups=4, size=25, seed=3):
    r = np.random.default_rng(seed)
    rows = [
        (i, j) for i in range(groups * size) for j in range(i) if r.random() < (0.3 if i // size == j // size else 0.01)
    ]
    return pd.DataFrame([(f"{i:03d}", f"{j:03d}") for i, j in rows], columns=["origin", "destination"])


def test_vectors_find_the_planted_groups_and_repeat():
    how = nv.Settings(size=16, walks_per_hub=10, length=40, window=5, epochs=3)
    z, loss = nv.train(planted(), how)
    again, _ = nv.train(planted(), how)
    assert np.array_equal(z, again)
    assert loss[-1] < loss[0]
    group = z.index.astype(int) // 25
    same = group.to_numpy()[:, None] == group.to_numpy()[None, :]
    near = z.to_numpy() @ z.to_numpy().T
    assert near[same].mean() > near[~same].mean() + 0.4


def test_bad_settings_are_refused(small):
    _, graph = nv.undirected(small)
    with pytest.raises(ValueError):
        nv.random_walks(graph, nv.Settings(p=0))
