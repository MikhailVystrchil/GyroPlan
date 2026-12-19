import tomllib
from dataclasses import dataclass
from pathlib import Path

from src.geometry import Angle, Distance

from .observations import AngleObs, AzimuthObs, DistanceObs, Observation


@dataclass(frozen=True)
class Accuracy:
    """Средние квадратические погрешности измерений."""
    distance: Distance
    angle: Angle
    azimuth: Angle

    @classmethod
    def from_toml(cls, path: str | Path) -> "Accuracy":
        with open(path, "rb") as f:
            cfg = tomllib.load(f)["accuracy"]
        return cls(
            Distance(cfg["distance_m"]),
            Angle.from_arcsec(cfg["angle_arcsec"]),
            Angle.from_arcsec(cfg["azimuth_arcsec"]),
        )

    def sigma(self, obs: Observation) -> float:
        """СКП измерения в метрах (длины) или радианах (углы)."""
        match obs:
            case DistanceObs():
                return self.distance.m
            case AngleObs():
                return self.angle.rad
            case AzimuthObs():
                return self.azimuth.rad