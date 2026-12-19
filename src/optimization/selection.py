from dataclasses import dataclass
from math import sqrt

from loguru import logger

from src.network import Network
from src.precision import Accuracy
from src.precision.observations import Observation

from .problem import Problem, Step, build_problem
from .strategies import DEFAULT_STRATEGY, SelectionStrategy, resolve_strategy
from .update import max_variance


@dataclass(frozen=True)
class Selection:
    """Выбранные стороны, наибольшая СКП до и после добавления азимутов и ход поиска."""
    sides: list[tuple[int, int]]
    max_sigma: float
    baseline_max_sigma: float
    trace: list[Step]


def solve(p: Problem, count: int, method: str | SelectionStrategy = DEFAULT_STRATEGY) -> Selection:
    """Выбирает `count` сторон заданной стратегией (по имени или экземпляром)."""
    p.check_count(count)
    result = resolve_strategy(method).select(p, count)
    return Selection(sorted(p.sides[c] for c in result.chosen), p.sigma(result.chosen), sqrt(max_variance(p.Q0)), result.trace)


def select_azimuth_sides(
    net: Network, observations: list[Observation], accuracy: Accuracy, count: int,
    method: str | SelectionStrategy = DEFAULT_STRATEGY,
) -> Selection:
    """Выбирает `count` сторон для гироскопических азимутов, минимизируя наибольшую СКП положения пункта."""
    strategy = resolve_strategy(method)
    selection = solve(build_problem(net, observations, accuracy), count, strategy)
    logger.info(
        "Выбор {} сторон ({}): максимум СКП {:.3f} → {:.3f} м", count, strategy.name, selection.baseline_max_sigma, selection.max_sigma
    )
    return selection


__all__ = ["Problem", "Selection", "Step", "build_problem", "select_azimuth_sides", "solve"]
