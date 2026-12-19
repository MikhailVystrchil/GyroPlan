from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter

from src.network import Network
from src.precision import Accuracy
from src.precision.observations import Observation

from .problem import build_problem
from .selection import Selection, solve
from .strategies import GeneticStrategy, GreedyStrategy, GreedySwapStrategy, SelectionStrategy, SimulatedAnnealingStrategy, resolve_strategy


@dataclass(frozen=True)
class StrategyRun:
    """Результат одной стратегии в эксперименте: подпись, выбранные стороны и время расчёта."""
    label: str
    selection: Selection
    seconds: float


def default_strategies() -> dict[str, SelectionStrategy]:
    """Четыре основные стратегии с параметрами по умолчанию."""
    return {
        "greedy": GreedyStrategy(), "swap": GreedySwapStrategy(),
        "annealing": SimulatedAnnealingStrategy(), "genetic": GeneticStrategy(),
    }


def compare_strategies(
    net: Network, observations: list[Observation], accuracy: Accuracy, count: int,
    strategies: Mapping[str, str | SelectionStrategy] | None = None,
) -> list[StrategyRun]:
    """Решает одну и ту же задачу несколькими стратегиями (подпись → имя или экземпляр) и замеряет время."""
    problem = build_problem(net, observations, accuracy)
    runs = []
    for label, item in (strategies or default_strategies()).items():
        strategy = resolve_strategy(item)
        start = perf_counter()
        selection = solve(problem, count, strategy)
        runs.append(StrategyRun(label, selection, perf_counter() - start))
    return runs
