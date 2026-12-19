from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..problem import Problem
from .base import SearchResult, SelectionStrategy


@dataclass(frozen=True)
class SimulatedAnnealingStrategy(SelectionStrategy):
    """Имитация отжига: случайная замена одной стороны; ухудшение принимается с вероятностью exp(−δ/T).

    δ — относительное ухудшение наибольшей дисперсии, температура T падает от `initial_temperature` до
    `final_temperature` по геометрической прогрессии. Стартовый набор — случайный или результат `start`.
    """

    iterations: int = 20_000
    initial_temperature: float = 0.05
    final_temperature: float = 1e-4
    seed: int | None = 0
    start: SelectionStrategy | None = None

    name: ClassVar[str] = "annealing"

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError("iterations должно быть не меньше 1")
        if not 0 < self.final_temperature <= self.initial_temperature:
            raise ValueError("Нужно 0 < final_temperature <= initial_temperature")

    def select(self, problem: Problem, count: int) -> SearchResult:
        p, m = problem, len(problem.sides)
        if count == 0 or count == m:
            chosen = list(range(count))
            return SearchResult(chosen, [p.step(self.name, chosen)])
        rng = np.random.default_rng(self.seed)
        chosen = list(self.start.select(p, count).chosen) if self.start else rng.choice(m, count, replace=False).tolist()
        taken = set(chosen)
        free = [c for c in range(m) if c not in taken]
        current = p.variance(chosen)
        best, best_set = current, chosen[:]
        trace = [p.step(self.name, best_set)]
        ratio = self.final_temperature / self.initial_temperature
        for it in range(self.iterations):
            temperature = self.initial_temperature * ratio ** (it / self.iterations)
            pos, j = int(rng.integers(count)), int(rng.integers(len(free)))
            old, new = chosen[pos], free[j]
            chosen[pos] = new
            candidate = p.variance(chosen)
            delta = (candidate - current) / current
            if delta <= 0 or rng.random() < np.exp(-delta / temperature):
                free[j], current = old, candidate
                if current < best * (1 - 1e-12):
                    best, best_set = current, chosen[:]
                    trace.append(p.step(self.name, best_set))
            else:
                chosen[pos] = old
        return SearchResult(best_set, trace)
