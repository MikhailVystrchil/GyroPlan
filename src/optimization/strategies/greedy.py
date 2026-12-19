from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..problem import Problem, Step
from ..update import candidate_variances, posterior
from .base import SearchResult, SelectionStrategy


@dataclass(frozen=True)
class GreedyStrategy(SelectionStrategy):
    """Жадный выбор: на каждом шаге добавляется сторона, дающая наименьшую наибольшую погрешность."""

    name: ClassVar[str] = "greedy"

    def select(self, problem: Problem, count: int) -> SearchResult:
        p = problem
        chosen: list[int] = []
        trace: list[Step] = []
        for _ in range(count):
            variances = candidate_variances(posterior(p.Q0, p.G, p.w, chosen), p.G, p.w)
            variances[chosen] = np.inf
            chosen.append(int(variances.argmin()))
            trace.append(p.step(self.name, chosen))
        return SearchResult(chosen, trace)
