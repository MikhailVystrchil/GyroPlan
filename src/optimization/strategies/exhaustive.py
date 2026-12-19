from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import ClassVar

from ..problem import Problem
from .base import SearchResult, SelectionStrategy

EXHAUSTIVE_LIMIT = 200_000


@dataclass(frozen=True)
class ExhaustiveStrategy(SelectionStrategy):
    """Точный перебор всех сочетаний (не более `limit` сочетаний)."""

    limit: int = EXHAUSTIVE_LIMIT

    name: ClassVar[str] = "exhaustive"

    def select(self, problem: Problem, count: int) -> SearchResult:
        p = problem
        if comb(len(p.sides), count) > self.limit:
            raise ValueError(f"Слишком много сочетаний: C({len(p.sides)}, {count}); используйте другую стратегию")
        best = list(min(combinations(range(len(p.sides)), count), key=p.variance))
        return SearchResult(best, [p.step(self.name, best)])
