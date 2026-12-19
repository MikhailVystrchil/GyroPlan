from dataclasses import dataclass
from math import pi

from .angle import TAU, Angle


@dataclass(frozen=True)
class Azimuth(Angle):
    """Дирекционный угол (азимут), приведённый к [0, 2π)."""

    def __post_init__(self):
        object.__setattr__(self, "rad", self.rad % TAU)

    def reverse(self) -> "Azimuth":
        return Azimuth(self.rad + pi)

    def __add__(self, angle: Angle) -> "Azimuth":
        return Azimuth(self.rad + angle.rad)

    def __sub__(self, other: "Azimuth") -> Angle:
        return Angle((self.rad - other.rad) % TAU)
