from dataclasses import dataclass
from math import sqrt

import numpy as np
from loguru import logger

from src.network import Network
from src.precision import Accuracy
from src.precision.observations import Observation

from .selection import Selection, build_problem, greedy, solve
from .update import candidate_variances, max_variance


@dataclass(frozen=True)
class SearchReport:
    """Данные для оценки поиска: ход, кривые по числу сторон, случайный выбор и оценки кандидатов."""
    selection: Selection
    counts: list[int]
    optimized: list[float]
    greedy: list[float]
    random_band: np.ndarray
    first_scores: dict[tuple[int, int], float]

    def summary(self) -> str:
        base, best, median = self.optimized[0], self.optimized[-1], self.random_band[-1, 1]
        return (
            f"{self.counts[-1]} сторон: наибольшая СКП {base:.3f} → {best:.3f} м (−{100 * (1 - best / base):.0f} %); "
            f"случайный выбор — медиана {median:.3f} м"
        )


def analyze_search(
    net: Network, observations: list[Observation], accuracy: Accuracy, count: int,
    method: str = "swap", samples: int = 300, seed: int = 0,
) -> SearchReport:
    """Решает задачу для 1..count сторон и сравнивает результат с жадным и случайным выбором."""
    p = build_problem(net, observations, accuracy)
    rng = np.random.default_rng(seed)
    base = sqrt(max_variance(p.Q0))
    optimized, greedy_sigma, band = [base], [base], [[base] * 3]
    for k in range(1, count + 1):
        selection = solve(p, k, method)
        optimized.append(selection.max_sigma)
        greedy_sigma.append(p.sigma(greedy(p, k)[0]))
        random = [p.sigma(rng.choice(len(p.sides), k, replace=False)) for _ in range(samples)]
        band.append(np.percentile(random, [5, 50, 95]))
    scores = np.sqrt(candidate_variances(p.Q0, p.G, p.w))
    report = SearchReport(selection, list(range(count + 1)), optimized, greedy_sigma, np.array(band), dict(zip(p.sides, scores.tolist())))
    logger.info(report.summary())
    return report
