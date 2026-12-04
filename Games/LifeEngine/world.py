"""Deterministic world rules, independent of rendering and wall-clock time."""

from collections import Counter
from dataclasses import dataclass
from math import ceil
from random import Random

from .config import Config
from .driver import ACTIONS, MOVES, Action, Driver, Observation, Tile
from .organism import BODY, CARDINALS, NORTH, CellKind, Organism, Point, add, footprint, rotate


@dataclass(frozen=True)
class Birth:
    organism_id: int
    parent_id: int | None


@dataclass(frozen=True)
class Tick:
    tick: int
    population: int
    births: tuple[Birth, ...]
    deaths: tuple[int, ...]
    actions: dict[int, Action]
    starvation_deaths: tuple[int, ...] = ()
    cap_blocked_birth_attempts: int = 0
    food_spawn_probability: float | None = None


def birth_offsets() -> tuple[Point, ...]:
    body = set(BODY.values())
    neighbors = {add(cell, direction) for cell in body for direction in CARDINALS} - body
    candidates = {
        (nx - x, ny - y)
        for nx, ny in neighbors
        for x, y in body
    }
    return tuple(
        offset for offset in sorted(candidates)
        if body.isdisjoint(add(cell, offset) for cell in body)
    )


BIRTH_OFFSETS = birth_offsets()


class World:
    def __init__(self, config: Config, driver: Driver):
        self.config = config
        self.reproduction_cost = ceil(config.reproduction_energy_multiplier * len(BODY))
        self.driver = driver
        self.rng = Random(config.seed)
        self.tick = 0
        self.organisms: dict[int, Organism] = {}
        self.occupancy: dict[Point, int] = {}
        self.food: set[Point] = set()
        self.walls: set[Point] = set()
        self._next_id = 1
        self.width = len(config.map[0])
        self.height = len(config.map)
        anchors = []
        for y, row in enumerate(config.map):
            for x, tile in enumerate(row):
                if tile == "#":
                    self.walls.add((x, y))
                elif tile == "*":
                    self.food.add((x, y))
                elif tile == "O":
                    anchors.append((x, y))
        self.floor = tuple(
            (x, y) for y in range(self.height) for x in range(self.width)
            if (x, y) not in self.walls
        )
        self._floor_set = set(self.floor)
        hard_limit = config.hard_population_limit
        if hard_limit is not None and len(anchors) > hard_limit:
            raise ValueError("founder count exceeds hard_population_limit")
        founders = []
        for anchor in anchors:
            if not self._fits(footprint(anchor, 0).values()):
                raise ValueError(f"founder footprint at {anchor} overlaps terrain or another founder")
            founders.append(self._birth(anchor, 0))
        self.founders = tuple(founders)

    def _birth(self, anchor: Point, orientation: int, parent_id: int | None = None) -> Birth:
        organism_id = self._next_id
        self._next_id += 1
        self.organisms[organism_id] = Organism(
            organism_id, anchor, orientation, energy=self.config.starting_energy
        )
        self.occupancy.update(dict.fromkeys(footprint(anchor, orientation).values(), organism_id))
        self.driver.on_birth(organism_id, parent_id)
        return Birth(organism_id, parent_id)

    def _fits(self, cells, organism_id: int | None = None) -> bool:
        return all(
            point in self._floor_set
            and (point not in self.occupancy or self.occupancy[point] == organism_id)
            for point in cells
        )

    def _tile(self, point: Point, organism_id: int) -> Tile:
        if point not in self._floor_set:
            return Tile.WALL
        occupant = self.occupancy.get(point)
        if occupant is not None:
            return Tile.SELF if occupant == organism_id else Tile.ORGANISM
        return Tile.FOOD if point in self.food else Tile.EMPTY

    def _pose(self, organism: Organism, action: Action) -> tuple[Point, int]:
        if action in MOVES:
            return add(organism.anchor, MOVES[action]), organism.orientation
        turn = {Action.LEFT: -1, Action.RIGHT: 1}.get(action, 0)
        return organism.anchor, (organism.orientation + turn) % 4

    def _observe(self, organism: Organism) -> Observation:
        body = footprint(organism.anchor, organism.orientation)
        mouth_neighbors = tuple(
            self._tile(add(body[CellKind.MOUTH], direction), organism.id)
            for direction in CARDINALS
        )
        point = body[CellKind.EYE]
        forward = rotate(NORTH, organism.orientation)
        sight = []
        for _ in range(self.config.vision_range):
            point = add(point, forward)
            tile = self._tile(point, organism.id)
            sight.append(tile)
            if tile in (Tile.WALL, Tile.ORGANISM, Tile.SELF):
                break
        legal = tuple(
            action for action in ACTIONS
            if self._fits(footprint(*self._pose(organism, action)).values(), organism.id)
        )
        return Observation(organism.orientation, organism.age, organism.energy,
                           mouth_neighbors, tuple(sight), legal)

    def _move(self, actions: dict[int, Action]) -> None:
        poses = {
            key: self._pose(self.organisms[key], action)
            for key, action in actions.items() if action != Action.WAIT
        }
        claims = {key: set(footprint(*pose).values()) for key, pose in poses.items()}
        counts = Counter(point for cells in claims.values() for point in cells)
        for key, cells in claims.items():
            if any(counts[point] > 1 for point in cells):
                continue
            organism = self.organisms[key]
            for point in footprint(organism.anchor, organism.orientation).values():
                del self.occupancy[point]
            organism.anchor, organism.orientation = poses[key]
            self.occupancy.update(dict.fromkeys(cells, key))

    def _feed(self) -> None:
        claims: dict[Point, list[int]] = {}
        for organism in self.organisms.values():
            mouth = footprint(organism.anchor, organism.orientation)[CellKind.MOUTH]
            for direction in CARDINALS:
                point = add(mouth, direction)
                if point in self.food and point not in self.occupancy:
                    claims.setdefault(point, []).append(organism.id)
        for point, contenders in claims.items():
            winner = contenders[0] if len(contenders) == 1 else self.rng.choice(contenders)
            self.organisms[winner].energy += self.config.food_energy
            self.food.remove(point)

    def _reproduce(self, organism: Organism) -> Birth | None:
        anchors = [add(organism.anchor, rotate(offset, organism.orientation))
                   for offset in BIRTH_OFFSETS]
        self.rng.shuffle(anchors)
        for anchor in anchors:
            if self._fits(footprint(anchor, organism.orientation).values()):
                organism.energy -= self.reproduction_cost
                return self._birth(anchor, organism.orientation, organism.id)
        return None

    def _apply_upkeep(self, organism: Organism) -> None:
        cost = self.config.upkeep_energy_per_tick
        if cost == 0:
            return
        if organism.energy < cost:
            organism.energy = 0
            organism.health -= 1
        else:
            organism.energy -= cost
            organism.health = min(len(BODY), organism.health + 1)

    def _food_spawn_probability(self) -> float:
        base = self.config.food_spawn_probability
        soft = self.config.soft_population_limit
        hard = self.config.hard_population_limit
        population = len(self.organisms)
        if soft is None or population <= soft:
            return base
        if hard is None:
            return base * soft / population
        return base * max(0, hard - population) / (hard - soft)

    def step(self) -> Tick:
        observations = {key: self._observe(org) for key, org in self.organisms.items()}
        requested = self.driver.act(observations)
        actions = {}
        for key, obs in observations.items():
            action = requested.get(key, Action.WAIT)
            actions[key] = action if isinstance(action, Action) and action in obs.legal_actions else Action.WAIT
        self._move(actions)
        self._feed()

        births = []
        deaths = []
        starvation_deaths = []
        for organism in self.organisms.values():
            organism.age += 1
            self._apply_upkeep(organism)
            if organism.age >= self.config.lifetime_per_cell * len(BODY):
                deaths.append(organism.id)
            elif organism.health <= 0:
                deaths.append(organism.id)
                starvation_deaths.append(organism.id)
        for key in deaths:
            organism = self.organisms.pop(key)
            for point in footprint(organism.anchor, organism.orientation).values():
                del self.occupancy[point]
            self.driver.on_death(key)
        parents = [org for org in self.organisms.values() if org.energy >= self.reproduction_cost]
        hard_limit = self.config.hard_population_limit
        if hard_limit is not None and len(self.organisms) + len(parents) > hard_limit:
            self.rng.shuffle(parents)
        blocked = 0
        for index, organism in enumerate(parents):
            if hard_limit is not None and len(self.organisms) >= hard_limit:
                blocked = len(parents) - index
                break
            birth = self._reproduce(organism)
            if birth is not None:
                births.append(birth)

        probability = self._food_spawn_probability()
        if probability:
            for point in self.floor:
                if point not in self.occupancy and point not in self.food:
                    if self.rng.random() < probability:
                        self.food.add(point)
        self.tick += 1
        return Tick(self.tick, len(self.organisms), tuple(births), tuple(deaths), actions,
                    tuple(starvation_deaths), blocked, probability)
