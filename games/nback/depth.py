"""Simultaneous binary recall at all depths 1 through D."""
from typing import NamedTuple

import numpy as np


class Fitness(NamedTuple):
    mastered: int
    frontier: float
    mean: float


def accuracy(answers, stream):
    """Each output has its own warm-up. All earlier symbols remain visible to scoring only."""
    depth = answers.shape[-1]
    if not 1 <= depth < len(stream) or answers.shape[-2] != len(stream):
        raise ValueError("Need one prediction per symbol and a stream longer than the depth")
    time = np.arange(len(stream))[:, None]
    source = time - np.arange(1, depth + 1)
    valid = source >= 0
    correct = answers == np.asarray(stream)[source]
    return (correct & valid).sum(axis=-2) / valid.sum(axis=0)


def fitness(scores, threshold=.95):
    failed = np.flatnonzero(scores < threshold)
    mastered = int(failed[0]) if failed.size else len(scores)
    frontier = float(scores[mastered]) if failed.size else 1.
    return Fitness(mastered, frontier, float(np.mean(scores)))


def evaluate(driver, players, stream, depth):
    if driver.outputs != depth:
        raise ValueError("One binary output required per depth")
    if hasattr(driver, "score_population"):
        return driver.score_population(players, stream)
    scores = accuracy(driver.predict(players, stream), stream)
    return [fitness(row) for row in scores]
