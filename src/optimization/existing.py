from dataclasses import dataclass, replace
from math import sqrt

from src.network import Network
from src.precision import Accuracy, polyline_scheme

from .selection import build_problem, solve
from .update import max_variance


@dataclass(frozen=True)
class ExistingComparison:
    """Наибольшая СКП положения: без азимутов, с имеющимися сторонами и с добавленными; в сравнении с идеальным размещением."""
    existing: list[tuple[int, int]]
    added: list[tuple[int, int]]
    sigma_none: float
    sigma_existing: float
    sigma_existing_ideal: float
    sigma_total: float
    sigma_total_ideal: float


def compare_with_ideal(
    net: Network, accuracy: Accuracy, added: list[tuple[int, int]], method: str = "swap"
) -> ExistingComparison:
    """Сравнивает имеющиеся (net.azimuths) и добавленные стороны с оптимальным размещением того же числа сторон с нуля."""
    bare = replace(net, azimuths=[])
    p = build_problem(bare, polyline_scheme(bare), accuracy)
    existing = [tuple(sorted(s)) for s in net.azimuths]
    added = [tuple(sorted(s)) for s in added]

    def sigma(sides: list[tuple[int, int]]) -> float:
        idx = [p.sides.index(s) for s in sides if s in p.sides]
        return p.sigma(idx) if idx else sqrt(max_variance(p.Q0))

    def ideal(count: int) -> float:
        return solve(p, count, method).max_sigma if count else sqrt(max_variance(p.Q0))

    return ExistingComparison(
        existing, added, sqrt(max_variance(p.Q0)), sigma(existing), ideal(len(existing)),
        sigma(existing + added), ideal(len(existing) + len(added)),
    )
