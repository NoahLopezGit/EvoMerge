"""Fixed-delay prediction on shared random symbol streams."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    delay: int = 1
    length: int = 100
    population: int = 100
    parents: int = 20
    indicators: int = 2

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()):
            raise ValueError("Game settings must be integers")
        if not 1 <= self.delay < self.length or self.indicators < 2:
            raise ValueError("Require 1 <= delay < length and at least two indicators")
        if not 1 <= self.parents <= self.population:
            raise ValueError("Invalid parent or population count")


def evaluate(driver, players, stream, delay):
    """Return each player's fraction correct after the unscored warm-up."""
    if not 1 <= delay < len(stream):
        raise ValueError("Invalid delay")
    answers = np.asarray(driver.predict(players, stream))
    if answers.shape != (len(players), len(stream)):
        raise ValueError("Expected one prediction per player per symbol")
    return (answers[:, delay:] == np.asarray(stream[:-delay])).mean(axis=1)


def run_generations(driver, config, generations, seed, report, *, evaluator=evaluate,
                    crossover_rate=0., should_stop=None):
    """Evaluate in birth order, preserving survivors and resolving ties by age."""
    if generations < 1:
        raise ValueError("Need at least one generation")
    if not 0 <= crossover_rate <= 1 or (crossover_rate and config.parents < 2):
        raise ValueError("Crossover needs two or more parents and a probability in [0, 1]")
    rng = np.random.default_rng(seed)
    # Keep game streams independent of all mating decisions.
    mating = np.random.default_rng(rng.bit_generator.jumped()) if crossover_rate else None
    active = {}
    next_id = 0
    parents = []
    try:
        for generation in range(1, generations + 1):
            for i in range(config.population - len(active)):
                parent = parents[i % len(parents)] if parents else None
                if parents and mating is not None and mating.random() < crossover_rate:
                    mate = parents[(i + int(mating.integers(1, len(parents)))) % len(parents)]
                    driver.on_birth(next_id, parent, mate=mate)
                else:
                    driver.on_birth(next_id, parent)
                active[next_id] = None
                next_id += 1
            stream = rng.integers(config.indicators, size=config.length)
            scores = evaluator(driver, list(active), stream, config.delay)
            ranked = sorted(zip(active, scores), key=lambda pair: pair[1], reverse=True)
            report(generation, ranked)
            if should_stop is not None and should_stop():
                break
            parents = [pid for pid, _ in ranked[:config.parents]]
            for pid, score in ranked[config.parents:]:
                driver.on_death(pid, score)
                del active[pid]
    finally:
        for pid in active:
            driver.on_death(pid, None)
