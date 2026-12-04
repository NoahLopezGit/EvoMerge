"""Configuration for a seeded Life Engine run."""

import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

from .organism import footprint


def generate_map(
    width: int,
    length: int,
    *,
    seed: int = 0,
    founder_count: int = 2,
    wall_probability: float = 0.05,
    initial_food_probability: float = 0.1,
    border_walls: bool = True,
) -> tuple[str, ...]:
    """Generate ASCII rows using a random stream independent of the simulation."""
    for name, value in (("width", width), ("length", length), ("founder_count", founder_count),
                        ("seed", seed)):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
    if type(border_walls) is not bool:
        raise ValueError("border_walls must be a boolean")
    margin = int(border_walls)
    if min(width, length) <= 2 * margin or founder_count < 0:
        raise ValueError("map must have at least one floor cell and founder_count must be nonnegative")
    for name, value in (("wall_probability", wall_probability),
                        ("initial_food_probability", initial_food_probability)):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")

    rng = Random(seed)
    grid = [["#"] * width for _ in range(length)]
    floor = [(x, y) for y in range(margin, length - margin)
             for x in range(margin, width - margin)]
    available = set(floor)
    if founder_count:
        candidates = floor.copy()
        rng.shuffle(candidates)
        remaining = founder_count
        for x, y in candidates:
            cells = tuple(footprint((x, y), 0).values())
            if available.issuperset(cells):
                available.difference_update(cells)
                for cell_x, cell_y in cells:
                    grid[cell_y][cell_x] = "."
                grid[y][x] = "O"
                remaining -= 1
                if remaining == 0:
                    break
        if remaining:
            raise ValueError(f"could not place {founder_count} founders on a {width}×{length} map; "
                             "increase the dimensions or reduce founder_count")

    for x, y in floor:
        if (x, y) in available and rng.random() >= wall_probability:
            grid[y][x] = "*" if rng.random() < initial_food_probability else "."
    return tuple("".join(row) for row in grid)


@dataclass(frozen=True)
class Config:
    map: tuple[str, ...]
    seed: int = 0
    ticks: int = 300
    food_spawn_probability: float = 0.025
    lifetime_per_cell: int = 100
    vision_range: int = 5
    mutation_sigma: float = 0.15
    hard_population_limit: int | None = None
    soft_population_limit: int | None = None
    upkeep_energy_per_tick: int = 0
    food_energy: int = 1
    starting_energy: int = 0
    reproduction_energy_multiplier: float = 1

    def __post_init__(self) -> None:
        if not self.map or not self.map[0] or any(
            len(row) != len(self.map[0]) or set(row) - set(".#*O") for row in self.map
        ):
            raise ValueError("map must be a nonempty rectangle using '.', '#', '*', and 'O'")
        for name in ("seed", "ticks", "lifetime_per_cell", "vision_range"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.ticks < 0 or self.lifetime_per_cell < 1 or self.vision_range < 1:
            raise ValueError("ticks must be nonnegative, and lifetime and vision must be positive")
        if not 0 <= self.food_spawn_probability <= 1:
            raise ValueError("food_spawn_probability must be between 0 and 1")
        if not 0 <= self.mutation_sigma < float("inf"):
            raise ValueError("mutation_sigma must be finite and nonnegative")
        for name in ("hard_population_limit", "soft_population_limit"):
            limit = getattr(self, name)
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValueError(f"{name} must be a positive integer or null")
        soft, hard = self.soft_population_limit, self.hard_population_limit
        if soft is not None and hard is not None and soft >= hard:
            raise ValueError("soft_population_limit must be less than hard_population_limit")
        for name in ("upkeep_energy_per_tick", "food_energy", "starting_energy"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        multiplier = self.reproduction_energy_multiplier
        if type(multiplier) not in (int, float) or not 0 <= multiplier < float("inf"):
            raise ValueError("reproduction_energy_multiplier must be finite and nonnegative")

    @classmethod
    def load(cls, path: Path) -> "Config":
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict) or ("map" in values) == ("map_generation" in values):
            raise ValueError("config must supply exactly one of map or map_generation")
        if "map_generation" in values:
            parameters = values.pop("map_generation")
            if not isinstance(parameters, dict):
                raise ValueError("map_generation must be an object")
            values["map"] = generate_map(seed=values.get("seed", 0), **parameters)
        else:
            rows = values["map"]
            if not isinstance(rows, list) or any(not isinstance(row, str) for row in rows):
                raise ValueError("map must be an array of strings")
            values["map"] = tuple(rows)
        return cls(**values)
