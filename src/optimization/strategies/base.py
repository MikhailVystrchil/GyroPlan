from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from ..problem import Problem, Step


@dataclass(frozen=True)
class SearchResult:
    """Результат стратегии: индексы выбранных кандидатов в `Problem.sides` и ход поиска."""
    chosen: list[int]
    trace: list[Step]


class SelectionStrategy(ABC):
    """Стратегия выбора `count` сторон из кандидатов задачи. Параметры стратегии — поля её датакласса."""

    name: ClassVar[str]

    @abstractmethod
    def select(self, problem: Problem, count: int) -> SearchResult:
        """Выбирает `count` разных кандидатов, минимизируя наибольшую СКП положения пункта."""
