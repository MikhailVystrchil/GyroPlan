from dataclasses import dataclass
from math import degrees, pi, radians

TAU = 2 * pi


@dataclass(frozen=True)
class Angle:
    rad: float

    @classmethod
    def from_deg(cls, deg: float) -> "Angle":
        return cls(radians(deg))

    @property
    def deg(self) -> float:
        return degrees(self.rad)

    @classmethod
    def from_arcsec(cls, arcsec: float) -> "Angle":
        return cls(radians(arcsec / 3600))

    @property
    def arcsec(self) -> float:
        return degrees(self.rad) * 3600

    def __add__(self, other: "Angle") -> "Angle":
        return Angle(self.rad + other.rad)

    def __sub__(self, other: "Angle") -> "Angle":
        return Angle(self.rad - other.rad)
