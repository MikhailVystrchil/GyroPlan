from .annealing import SimulatedAnnealingStrategy
from .base import SearchResult, SelectionStrategy
from .exhaustive import EXHAUSTIVE_LIMIT, ExhaustiveStrategy
from .genetic import GeneticStrategy
from .greedy import GreedyStrategy
from .swap import GreedySwapStrategy
from .worst import WorstStrategy

STRATEGIES: dict[str, type[SelectionStrategy]] = {
    cls.name: cls
    for cls in (GreedyStrategy, GreedySwapStrategy, SimulatedAnnealingStrategy, GeneticStrategy, ExhaustiveStrategy)
}
DEFAULT_STRATEGY = GreedySwapStrategy.name


def resolve_strategy(method: str | SelectionStrategy) -> SelectionStrategy:
    """Стратегия по имени (с параметрами по умолчанию) или готовый экземпляр."""
    if isinstance(method, SelectionStrategy):
        return method
    if method not in STRATEGIES:
        raise ValueError(f"Неизвестная стратегия {method!r}; доступны: {', '.join(STRATEGIES)}")
    return STRATEGIES[method]()


__all__ = [
    "DEFAULT_STRATEGY", "EXHAUSTIVE_LIMIT", "STRATEGIES", "ExhaustiveStrategy", "GeneticStrategy", "GreedyStrategy",
    "GreedySwapStrategy", "SearchResult", "SelectionStrategy", "SimulatedAnnealingStrategy", "WorstStrategy",
    "resolve_strategy",
]
