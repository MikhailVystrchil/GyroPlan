from dataclasses import dataclass
from math import atan2, hypot

from .azimuth import Azimuth
from .distance import Distance
from .point import Point


@dataclass(frozen=True)
class Direction:
    """Направление от одного пункта к другому."""
    start: Point
    end: Point

    @property
    def distance(self) -> Distance:
        return Distance(hypot(self.end.x - self.start.x, self.end.y - self.start.y))

    @property
    def azimuth(self) -> Azimuth:
        return Azimuth(atan2(self.end.y - self.start.y, self.end.x - self.start.x))

    def reverse(self) -> "Direction":
        return Direction(self.end, self.start)
