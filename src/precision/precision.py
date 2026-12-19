import tomllib
from dataclasses import dataclass
from pathlib import Path

from src.geometry import Angle, Distance


@dataclass(frozen=True)
class Accuracy:
    """Средние квадратические погрешности измерений."""
    distance: Distance
    angle: Angle

    @classmethod
    def from_toml(cls, path: str | Path) -> "Accuracy":
        with open(path, "rb") as f:
            cfg = tomllib.load(f)["accuracy"]
        return cls(Distance(cfg["distance_m"]), Angle.from_arcsec(cfg["angle_arcsec"]))
