import tomllib
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

from loguru import logger

from src.geometry import Distance
from src.network import Network
from src.precision import Accuracy
from src.precision.observations import Observation

from .selection import Selection, build_problem, solve
from .update import max_variance


@dataclass(frozen=True)
class Tolerance:
    """Предельно допустимая погрешность положения пункта; предельная = factor · СКП."""
    limit: Distance
    factor: float

    @classmethod
    def from_toml(cls, path: str | Path) -> "Tolerance":
        with open(path, "rb") as f:
            cfg = tomllib.load(f)["tolerance"]
        return cls(Distance(cfg["limit_m"]), cfg["factor"])

    @property
    def sigma(self) -> Distance:
        """Допустимая СКП положения пункта."""
        return Distance(self.limit.m / self.factor)


@dataclass(frozen=True)
class ToleranceResult:
    """Минимальный набор сторон под допуск; selection=None, если допуск недостижим."""
    tolerance: Tolerance
    selection: Selection | None
    best_possible: float
    curve: list[float]


def select_for_tolerance(
    net: Network, observations: list[Observation], accuracy: Accuracy, tolerance: Tolerance, method: str = "swap"
) -> ToleranceResult:
    """Находит наименьшее число сторон с азимутами, при котором наибольшая СКП пункта не больше допуска, и их положение."""
    p = build_problem(net, observations, accuracy)
    base, target = sqrt(max_variance(p.Q0)), tolerance.sigma.m
    best_possible = p.sigma(range(len(p.sides)))
    curve, selection = [base], None
    if base <= target:
        selection = Selection([], base, base, [])
    elif best_possible <= target:
        for count in range(1, len(p.sides) + 1):
            selection = solve(p, count, method)
            curve.append(selection.max_sigma)
            if selection.max_sigma <= target:
                break
    logger.info(
        "Допуск СКП {:.3f} м: {}", target,
        f"достаточно {len(selection.sides)} сторон" if selection else f"недостижим (лучшее возможное {best_possible:.3f} м)",
    )
    return ToleranceResult(tolerance, selection, best_possible, curve)
