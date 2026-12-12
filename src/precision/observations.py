from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from src.geometry import Point


def _azimuth_gradient(points: list[Point], i: int, j: int) -> dict[int, np.ndarray]:
    """Производные азимута i->j по координатам (x, y) пунктов i и j."""
    dx, dy = points[j].x - points[i].x, points[j].y - points[i].y
    g = np.array([dy, -dx]) / (dx * dx + dy * dy)
    return {i: g, j: -g}


@dataclass(frozen=True)
class DistanceObs:
    i: int
    j: int

    def gradient(self, points: list[Point]) -> dict[int, np.ndarray]:
        dx, dy = points[self.j].x - points[self.i].x, points[self.j].y - points[self.i].y
        u = np.array([dx, dy]) / np.hypot(dx, dy)
        return {self.i: -u, self.j: u}


@dataclass(frozen=True)
class AngleObs:
    """Угол на пункте `at` от направления на `back` до направления на `forward`."""
    at: int
    back: int
    forward: int

    def gradient(self, points: list[Point]) -> dict[int, np.ndarray]:
        g: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(2))
        for p, v in _azimuth_gradient(points, self.at, self.forward).items():
            g[p] += v
        for p, v in _azimuth_gradient(points, self.at, self.back).items():
            g[p] -= v
        return g


@dataclass(frozen=True)
class AzimuthObs:
    """Дирекционный угол стороны i -> j (например, из гироскопических измерений)."""
    i: int
    j: int

    def gradient(self, points: list[Point]) -> dict[int, np.ndarray]:
        return _azimuth_gradient(points, self.i, self.j)


Observation = DistanceObs | AngleObs | AzimuthObs