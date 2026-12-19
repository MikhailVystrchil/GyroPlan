from dataclasses import dataclass, field
from math import sqrt

import numpy as np
from loguru import logger

from src.network import Network
from src.precision import Accuracy
from src.precision.observations import Observation

from .selection import Selection, build_problem, solve
from .strategies import GreedyStrategy, WorstStrategy
from .update import max_variance, posterior


@dataclass(frozen=True)
class SearchReport:
    """Данные для оценки поиска: ход, кривые по числу сторон, случайный выбор и ошибки пунктов при выбранном размещении."""
    selection: Selection
    counts: list[int]
    optimized: list[float]
    greedy: list[float]
    worst: list[float]
    random_band: np.ndarray
    point_ids: list[int]
    sigma_before: np.ndarray
    sigma_after: np.ndarray
    sigma_xy_after: np.ndarray
    tolerance: float | None = None
    existing: list[tuple[int, int]] = field(default_factory=list)

    def summary(self) -> str:
        base, best, median = self.optimized[0], self.optimized[-1], self.random_band[-1, 1]
        kind = f"новых сторон (учтено {len(self.existing)} имеющихся)" if self.existing else "сторон"
        return (
            f"{self.counts[-1]} {kind}: наибольшая СКП {base:.3f} → {best:.3f} м (−{100 * (1 - best / base):.0f} %); "
            f"случайный выбор — медиана {median:.3f} м"
        )


def analyze_search(
    net: Network, observations: list[Observation], accuracy: Accuracy, count: int,
    method: str = "swap", samples: int = 300, seed: int = 0, tolerance: float | None = None,
) -> SearchReport:
    """Решает задачу для 1..count сторон, сравнивает с жадным и случайным выбором и считает ошибки пунктов."""
    p = build_problem(net, observations, accuracy)
    rng = np.random.default_rng(seed)
    base = sqrt(max_variance(p.Q0))
    optimized, greedy_sigma, worst_sigma, band = [base], [base], [base], [[base] * 3]
    for k in range(1, count + 1):
        selection = solve(p, k, method)
        optimized.append(selection.max_sigma)
        greedy_sigma.append(p.sigma(GreedyStrategy().select(p, k).chosen))
        worst_sigma.append(p.sigma(WorstStrategy().select(p, k).chosen))
        random = [p.sigma(rng.choice(len(p.sides), k, replace=False)) for _ in range(samples)]
        band.append(np.percentile(random, [5, 50, 95]))

    chosen = [p.sides.index(side) for side in selection.sides]
    before, after = np.diag(p.Q0), np.diag(posterior(p.Q0, p.G, p.w, chosen))
    report = SearchReport(
        selection, list(range(count + 1)), optimized, greedy_sigma, worst_sigma, np.array(band), list(p.point_ids),
        np.sqrt(before[0::2] + before[1::2]), np.sqrt(after[0::2] + after[1::2]),
        np.sqrt(np.c_[after[0::2], after[1::2]]), tolerance, [tuple(sorted(s)) for s in net.azimuths],
    )
    logger.info(report.summary())
    return report