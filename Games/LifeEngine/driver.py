"""Controller API and example drivers."""

from dataclasses import dataclass
from enum import Enum
from random import Random

from .evolution import founder_genome, mutate_genome
from .organism import CARDINALS, Point, rotate


class Action(str, Enum):
    WAIT = "wait"
    NORTH = "north"
    EAST = "east"
    SOUTH = "south"
    WEST = "west"
    LEFT = "left"
    RIGHT = "right"


MOVES = dict(zip((Action.NORTH, Action.EAST, Action.SOUTH, Action.WEST), CARDINALS))
ACTIONS = tuple(Action)


class Tile(str, Enum):
    EMPTY = "empty"
    WALL = "wall"
    FOOD = "food"
    ORGANISM = "organism"
    SELF = "self"


@dataclass(frozen=True)
class Observation:
    orientation: int
    age: int
    energy: int
    mouth_neighbors: tuple[Tile, ...]  # north, east, south, west
    sight: tuple[Tile, ...]  # near to far, starting outside the eye
    legal_actions: tuple[Action, ...]  # before simultaneous claims are resolved


class Driver:
    """One instance per simulation. Subclasses may store state by organism ID."""

    version = None

    def __init__(self, seed: int, vision_range: int, mutation_sigma: float):
        self.rng = Random(seed)
        self.vision_range = vision_range
        self.mutation_sigma = mutation_sigma

    def on_birth(self, organism_id: int, parent_id: int | None) -> None:
        pass

    def on_death(self, organism_id: int) -> None:
        pass

    def act(self, observations_by_id: dict[int, Observation]) -> dict[int, Action]:
        raise NotImplementedError


class RandomDriver(Driver):
    version = "1"

    def act(self, observations_by_id: dict[int, Observation]) -> dict[int, Action]:
        return {key: self.rng.choice(obs.legal_actions) for key, obs in observations_by_id.items()}


class ForagerDriver(Driver):
    version = "1"

    def act(self, observations_by_id: dict[int, Observation]) -> dict[int, Action]:
        return {key: self.choose(obs) for key, obs in observations_by_id.items()}

    def choose(self, obs: Observation) -> Action:
        if Tile.FOOD in obs.mouth_neighbors:
            return Action.WAIT
        if Tile.FOOD in obs.sight:
            forward = tuple(MOVES)[obs.orientation]
            if forward in obs.legal_actions:
                return forward
        choices = [action for action in obs.legal_actions if action != Action.WAIT]
        return self.rng.choice(choices) if choices else Action.WAIT


class NeuralDriver(Driver):
    """A single-layer neural controller. Offspring inherit mutated weights."""

    version = "1"

    def __init__(self, seed: int, vision_range: int, mutation_sigma: float):
        super().__init__(seed, vision_range, mutation_sigma)
        self.genomes = {}

    def on_birth(self, organism_id: int, parent_id: int | None) -> None:
        if parent_id is None:
            feature_count = 3 + len(CARDINALS) + (4 + self.vision_range) * len(Tile) + len(ACTIONS)
            genome = founder_genome(self.rng, len(ACTIONS), feature_count)
        else:
            genome = mutate_genome(self.rng, self.genomes[parent_id], self.mutation_sigma)
        self.genomes[organism_id] = genome

    def on_death(self, organism_id: int) -> None:
        del self.genomes[organism_id]

    def act(self, observations_by_id: dict[int, Observation]) -> dict[int, Action]:
        return {key: self.choose(key, obs) for key, obs in observations_by_id.items()}

    def choose(self, organism_id: int, obs: Observation) -> Action:
        sight = obs.sight + (None,) * (self.vision_range - len(obs.sight))
        features = (
            1.0,
            obs.energy / (1 + obs.energy),
            obs.age / (1 + obs.age),
            *(float(obs.orientation == direction) for direction in range(len(CARDINALS))),
            *(float(value == tile) for value in (*obs.mouth_neighbors, *sight) for tile in Tile),
            *(float(action in obs.legal_actions) for action in ACTIONS),
        )
        weights = self.genomes[organism_id]
        return max(
            obs.legal_actions,
            key=lambda action: sum(w * value for w, value in zip(weights[ACTIONS.index(action)], features)),
        )
