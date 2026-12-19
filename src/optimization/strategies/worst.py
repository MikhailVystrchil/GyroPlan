from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..problem import Problem
from ..update import candidate_variances, posterior
from .base import SearchResult, SelectionStrategy


@dataclass(frozen=True)
class WorstStrategy(SelectionStrategy):
    """Эвристика худшего выбора (для сравнения): жадно добавляем сторону, хуже всего снижающую погрешность, затем ухудшаем обменом."""

    name: ClassVar[str] = "worst"

    def select(self, problem: Problem, count: int) -> SearchResult:
        p = problem
        chosen: list[int] = []
        for _ in range(count):
            variances = candidate_variances(posterior(p.Q0, p.G, p.w, chosen), p.G, p.w)
            variances[chosen] = -np.inf
            chosen.append(int(variances.argmax()))
        current = p.variance(chosen)
        improved = True
        while improved:
            improved = False
            for pos in range(count):
                rest = chosen[:pos] + chosen[pos + 1 :]
                variances = candidate_variances(posterior(p.Q0, p.G, p.w, rest), p.G, p.w)
                variances[rest] = -np.inf
                c = int(variances.argmax())
                if variances[c] > current * (1 + 1e-9):
                    chosen[pos], current, improved = c, variances[c], True
        return SearchResult(chosen, [p.step(self.name, chosen)])
