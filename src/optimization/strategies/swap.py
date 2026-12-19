from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from ..problem import Problem
from ..update import candidate_variances, max_variance, posterior
from .base import SearchResult, SelectionStrategy
from .greedy import GreedyStrategy


@dataclass(frozen=True)
class GreedySwapStrategy(SelectionStrategy):
    """Стартовое решение (по умолчанию жадное) и улучшение обменом: заменяем по одной стороне на лучшую, пока выигрыш есть."""

    start: SelectionStrategy = field(default_factory=GreedyStrategy)

    name: ClassVar[str] = "swap"

    def select(self, problem: Problem, count: int) -> SearchResult:
        p = problem
        initial = self.start.select(p, count)
        chosen, trace = list(initial.chosen), list(initial.trace)
        best = max_variance(posterior(p.Q0, p.G, p.w, chosen))
        improved = True
        while improved:
            improved = False
            for pos in range(count):
                rest = chosen[:pos] + chosen[pos + 1 :]
                variances = candidate_variances(posterior(p.Q0, p.G, p.w, rest), p.G, p.w)
                variances[rest] = np.inf
                c = int(variances.argmin())
                if variances[c] < best * (1 - 1e-9):
                    chosen[pos], best, improved = c, variances[c], True
                    trace.append(p.step(self.name, chosen))
        return SearchResult(chosen, trace)
