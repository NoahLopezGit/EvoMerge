"""Body geometry and state for the first Life Engine experiment."""

from dataclasses import dataclass
from enum import Enum

Point = tuple[int, int]
NORTH, EAST, SOUTH, WEST = CARDINALS = ((0, -1), (1, 0), (0, 1), (-1, 0))


class CellKind(str, Enum):
    MOVER = "mover"
    MOUTH = "mouth"
    EYE = "eye"


# The mover is the pivot. At orientation zero the eye faces north.
BODY = {
    CellKind.MOVER: (0, 0),
    CellKind.MOUTH: (0, -1),
    CellKind.EYE: (1, 0),
}


def add(point: Point, offset: Point) -> Point:
    return point[0] + offset[0], point[1] + offset[1]


def rotate(offset: Point, orientation: int) -> Point:
    x, y = offset
    return ((x, y), (-y, x), (-x, -y), (y, -x))[orientation % 4]


def footprint(anchor: Point, orientation: int) -> dict[CellKind, Point]:
    return {kind: add(anchor, rotate(offset, orientation)) for kind, offset in BODY.items()}


@dataclass
class Organism:
    id: int
    anchor: Point
    orientation: int
    age: int = 0
    energy: int = 0
    health: int = len(BODY)
