from dataclasses import dataclass

import numpy as np

from src.network import Network
from src.precision import Accuracy
from src.precision.observations import Observation

from .selection import build_problem
from .update import candidate_variances, posterior


@dataclass(frozen=True)
class StepVariants:
    """Все варианты одного шага жадного алгоритма: стороны-кандидаты и наибольшая СКП после добавления каждой."""
    step: int
    chosen: tuple[int, int]
    sides: list[tuple[int, int]]
    sigmas: np.ndarray

    @property
    def best(self) -> float:
        return float(self.sigmas.min())

    def bin_count(self, bins: int) -> int:
        """Число столбцов гистограммы: один, если все варианты дают одинаковую СКП (иначе numpy не строит бины)."""
        return bins if np.ptp(self.sigmas) > 1e-9 else 1


def greedy_variants(
    net: Network, observations: list[Observation], accuracy: Accuracy, count: int
) -> list[StepVariants]:
    """Повторяет жадный выбор и сохраняет оценки всех вариантов на каждом из `count` шагов.

    Кандидаты — только допустимые стороны (вне зон обрушений и не короче минимальной длины);
    если их меньше `count`, выбрасывается ValueError.
    """
    if count < 1:
        raise ValueError("Число шагов должно быть не меньше 1")
    p = build_problem(net, observations, accuracy)
    p.check_count(count)
    chosen: list[int] = []
    steps: list[StepVariants] = []
    for step in range(1, count + 1):
        variances = candidate_variances(posterior(p.Q0, p.G, p.w, chosen), p.G, p.w)
        free = [c for c in range(len(p.sides)) if c not in chosen]
        best = free[int(variances[free].argmin())]
        steps.append(StepVariants(step, p.sides[best], [p.sides[c] for c in free], np.sqrt(variances[free])))
        chosen.append(best)
    return steps
