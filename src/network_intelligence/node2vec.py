"""Node2Vec: a position for every hub, learnt from the company it keeps.

The two hyper-parameters of the walk decide what "company" means:
    p  small: the walk keeps turning back, so a hub is described by its immediate circle
    q  small: the walk wanders off, so a hub is described by its role in the wider network
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .cpp import library


@dataclass(frozen=True)
class Settings:
    p: float = 1.0
    q: float = 0.5
    size: int = 64
    walks_per_hub: int = 10
    length: int = 80
    window: int = 10
    negatives: int = 5
    epochs: int = 5
    rate: float = 0.025
    weight: str = "trucks"  # "trucks": busy corridors are walked more often, "even": every corridor the same
    returns: bool = True  # word2vec also pairs a hub with itself when the walk comes back to it
    seed: int = 7


def _pointer(kind):
    return np.ctypeslib.ndpointer(kind, flags="C")


def undirected(legs: pd.DataFrame, weight: str = "trucks") -> tuple[list[str], csr_matrix]:
    """Hubs, and how many trucks ran between each pair of them in either direction."""
    hubs = sorted(set(legs.origin) | set(legs.destination))
    index = pd.Series(range(len(hubs)), hubs)
    a, b = index[legs.origin].to_numpy(), index[legs.destination].to_numpy()
    apart = a != b
    a, b = a[apart], b[apart]
    graph = csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(hubs),) * 2)
    graph.sum_duplicates()
    graph.sort_indices()
    if weight == "even":
        graph.data[:] = 1.0
    return hubs, graph


def random_walks(graph: csr_matrix, how: Settings) -> np.ndarray:
    hubs = graph.shape[0]
    out = np.empty((hubs * how.walks_per_hub, how.length), np.int32)
    run = library("node2vec").random_walks
    whole, real, big = ctypes.c_int64, ctypes.c_double, ctypes.c_uint64
    run.argtypes = [whole, _pointer(np.int64), _pointer(np.int32), _pointer(np.float64), real, real, whole, whole, big,
                    _pointer(np.int32)]  # fmt: skip
    if run(hubs, graph.indptr.astype(np.int64), graph.indices.astype(np.int32), graph.data.astype(np.float64),
           how.p, how.q, how.walks_per_hub, how.length, how.seed, out):  # fmt: skip
        raise ValueError(f"The walks refused these settings: {how}")
    return out


def skip_gram(walks: np.ndarray, hubs: int, how: Settings) -> tuple[np.ndarray, np.ndarray]:
    z, loss = np.empty((hubs, how.size), np.float32), np.empty(how.epochs)
    run = library("node2vec").skip_gram
    whole, real, big = ctypes.c_int64, ctypes.c_double, ctypes.c_uint64
    run.argtypes = [_pointer(np.int32), *[whole] * 8, real, big, _pointer(np.float32), _pointer(np.float64)]
    if run(np.ascontiguousarray(walks, np.int32), *walks.shape, hubs, how.size, how.window, how.negatives, how.epochs,
           int(how.returns), how.rate, how.seed, z, loss):  # fmt: skip
        raise ValueError(f"The skip-gram refused these settings: {how}")
    return z, loss


def train(legs: pd.DataFrame, how: Settings) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per hub (its vector, scaled to length one) and the loss after every epoch."""
    hubs, graph = undirected(legs, how.weight)
    z, loss = skip_gram(random_walks(graph, how), len(hubs), how)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    return pd.DataFrame(z, pd.Index(hubs, name="hub"), [f"z{i + 1}" for i in range(how.size)]), loss
