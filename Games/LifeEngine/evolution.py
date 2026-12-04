"""Heritable controller weights for asexual reproduction."""

from random import Random

Genome = tuple[tuple[float, ...], ...]


def founder_genome(rng: Random, outputs: int, inputs: int) -> Genome:
    return tuple(tuple(rng.gauss(0, 1) for _ in range(inputs)) for _ in range(outputs))


def mutate_genome(rng: Random, parent: Genome, sigma: float) -> Genome:
    return tuple(tuple(weight + rng.gauss(0, sigma) for weight in row) for row in parent)
