"""Sequence memory trials and generational evaluation."""
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Config:
    indicators: int = 2
    trials: int = 5
    passes: int = 3
    timeout_factor: int = 4
    population: int = 20
    parents: int = 4

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()):
            raise ValueError("Configuration values must be integers")
        if self.indicators < 2 or self.trials < 1 or not 1 <= self.passes <= self.trials:
            raise ValueError("Need at least two indicators and 1 <= passes <= trials")
        if self.timeout_factor < 2 or self.population < 1 or not 1 <= self.parents <= self.population:
            raise ValueError("Invalid timeout factor, population, or parent count")


@dataclass(frozen=True)
class Performance:
    level: int
    passes: int
    failures: int
    total_passes: int
    total_failures: int


def _valid_frame(action, indicators):
    return (isinstance(action, (list, tuple)) and len(action) == indicators
            and all(type(value) is int and value in (0, 1) for value in action))


def play_trial(driver, player_id, sequence, config):
    """Play one trial, returning whether the entire sequence was recalled."""
    driver.on_trial_start(player_id)
    zeros = [0] * config.indicators
    for item in sequence:
        frame = zeros.copy()
        frame[item] = 1
        driver.act(player_id, frame + [0])
        driver.act(player_id, zeros + [0])

    expected = 0
    pending = None
    for _ in range(config.timeout_factor * len(sequence)):
        action = driver.act(player_id, zeros + [1])
        if not _valid_frame(action, config.indicators):
            continue
        if sum(action) == 0:
            if pending is not None:
                if pending != sequence[expected]:
                    return False
                expected += 1
                if expected == len(sequence):
                    return True
                pending = None
        elif sum(action) == 1 and pending is None:
            pending = action.index(1)
    return False


def evaluate_player(driver, player_id, config, rng):
    level = 1
    total_passes = total_failures = 0
    while True:
        passed = 0
        for _ in range(config.trials):
            sequence = [rng.randrange(config.indicators) for _ in range(level)]
            passed += play_trial(driver, player_id, sequence, config)
        failed = config.trials - passed
        total_passes += passed
        total_failures += failed
        if passed < config.passes:
            return Performance(level, passed, failed, total_passes, total_failures)
        level += 1


def run_generations(driver, config, generations, seed=None, on_generation=None):
    """Return ranked results, optionally reporting each completed generation."""
    if type(generations) is not int or generations < 1:
        raise ValueError("generations must be a positive integer")
    rng = random.Random(seed)
    history = []
    active = []
    next_id = 0
    try:
        for _ in range(config.population):
            driver.on_birth(next_id, None)
            active.append(next_id)
            next_id += 1
        for generation in range(generations):
            results = [(pid, evaluate_player(driver, pid, config, rng)) for pid in active]
            ranked = sorted(results, key=lambda pair: (-pair[1].level, -pair[1].passes))
            history.append(ranked)
            if on_generation is not None:
                on_generation(generation + 1, ranked[:])
            if generation + 1 < generations:
                parents = [pid for pid, _ in ranked[:config.parents]]
                for index in range(config.population):
                    driver.on_birth(next_id, parents[index % len(parents)])
                    active.append(next_id)
                    next_id += 1
                for pid, performance in results:
                    driver.on_death(pid, performance)
                    active.remove(pid)
    finally:
        performances = dict(history[-1]) if history else {}
        for pid in active:
            driver.on_death(pid, performances.get(pid))
    return history
