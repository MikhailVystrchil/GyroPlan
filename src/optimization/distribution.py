import tomllib
from dataclasses import dataclass
from itertools import combinations
from math import comb, sqrt
from pathlib import Path

import numpy as np

from src.network import Network
from src.precision import Accuracy
from src.precision.observations import Observation

from .selection import Problem, build_problem, solve
from .strategies import GreedyStrategy


@dataclass(frozen=True)
class Sampling:
    """Сколько расстановок считать: все сочетания при их числе не больше exact_limit, иначе `samples` случайных."""
    samples: int = 100_000
    exact_limit: int = 200_000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.samples < 1 or self.exact_limit < 0:
            raise ValueError("samples должно быть не меньше 1, exact_limit — неотрицательным")

    @classmethod
    def from_toml(cls, path: str | Path) -> "Sampling":
        with open(path, "rb") as f:
            cfg = tomllib.load(f).get("distribution", {})
        return cls(**{key: cfg[key] for key in ("samples", "exact_limit", "seed") if key in cfg})


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Доверительный интервал Вильсона (95 %) для доли hits из n."""
    p = hits / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Distribution:
    """Распределение наибольшей СКП по расстановкам `count` сторон: все сочетания или случайная выборка."""
    count: int
    total: int
    exact: bool
    sigmas: np.ndarray
    optimum: float
    greedy: float

    def bin_count(self, bins: int) -> int:
        """Число столбцов гистограммы: один, если все расстановки дают одинаковую СКП."""
        return bins if np.ptp(self.sigmas) > 1e-9 else 1

    def hits(self, rel: float, reference: float | None = None) -> int:
        limit = (self.optimum if reference is None else reference) * (1 + rel) + 1e-12
        return int((self.sigmas <= limit).sum())

    def share(self, rel: float, reference: float | None = None) -> float:
        """Доля расстановок, не хуже референса (по умолчанию оптимума) более чем на rel."""
        return self.hits(rel, reference) / len(self.sigmas)

    def interval(self, rel: float, reference: float | None = None) -> tuple[float, float]:
        """95 %-й интервал доли: для полного перебора вырождается в точку."""
        share = self.share(rel, reference)
        return (share, share) if self.exact else wilson_interval(self.hits(rel, reference), len(self.sigmas))

    def variants(self, rel: float, reference: float | None = None) -> float:
        """Оценка числа расстановок, не хуже референса более чем на rel."""
        return self.share(rel, reference) * self.total


def _evaluate(p: Problem, combos: np.ndarray) -> np.ndarray:
    chunk = max(50, 2_000_000 // (p.Q0.shape[0] * combos.shape[1]))
    return np.sqrt(np.concatenate([p.variance_batch(combos[i : i + chunk]) for i in range(0, len(combos), chunk)]))


def sigma_distribution(
    net: Network, observations: list[Observation], accuracy: Accuracy, count: int,
    sampling: Sampling = Sampling(),
) -> Distribution:
    """Считает наибольшую СКП для всех сочетаний из `count` сторон или, если их слишком много, для случайной выборки.

    Кандидаты — только допустимые стороны (вне зон обрушений и не короче минимальной длины);
    если их меньше `count`, выбрасывается ValueError.
    """
    if count < 1:
        raise ValueError("Число сторон должно быть не меньше 1")
    p = build_problem(net, observations, accuracy)
    p.check_count(count)
    m, total = len(p.sides), comb(len(p.sides), count)
    exact = total <= sampling.exact_limit
    if exact:
        combos = np.array(list(combinations(range(m), count)))
    else:
        rng = np.random.default_rng(sampling.seed)
        combos = np.vstack([
            np.argpartition(rng.random((min(10_000, sampling.samples - i), m)), count, axis=1)[:, :count]
            for i in range(0, sampling.samples, 10_000)
        ])
    sigmas = np.sort(_evaluate(p, combos))
    best = min(float(sigmas[0]), solve(p, count, "swap").max_sigma)
    return Distribution(count, total, exact, sigmas, best, p.sigma(GreedyStrategy().select(p, count).chosen))
