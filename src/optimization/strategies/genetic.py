from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..problem import Problem
from .base import SearchResult, SelectionStrategy


@dataclass(frozen=True)
class GeneticStrategy(SelectionStrategy):
    """Генетический алгоритм: особь — набор из k сторон, приспособленность — наименьшая наибольшая дисперсия.

    Турнирный отбор, скрещивание (общие гены родителей плюс случайные из остальных), мутация (замена одного гена),
    элитизм. Популяция оценивается пачкой. `warm_start` — стратегия, чьё решение добавляется в начальную популяцию.
    """

    population: int = 60
    generations: int = 100
    mutation: float = 0.3
    elite: int = 2
    tournament: int = 3
    seed: int | None = 0
    warm_start: SelectionStrategy | None = None

    name: ClassVar[str] = "genetic"

    def __post_init__(self) -> None:
        if self.population < 2 or self.generations < 1 or self.tournament < 1:
            raise ValueError("population >= 2, generations >= 1, tournament >= 1")
        if not 0 <= self.elite < self.population:
            raise ValueError("elite должно быть в диапазоне [0, population)")
        if not 0 <= self.mutation <= 1:
            raise ValueError("mutation должно быть в диапазоне [0, 1]")

    def select(self, problem: Problem, count: int) -> SearchResult:
        p, m = problem, len(problem.sides)
        if count == 0 or count == m:
            chosen = list(range(count))
            return SearchResult(chosen, [p.step(self.name, chosen)])
        rng = np.random.default_rng(self.seed)
        pop = np.array([rng.choice(m, count, replace=False) for _ in range(self.population)])
        if self.warm_start is not None:
            pop[0] = self.warm_start.select(p, count).chosen
        fitness = p.variance_batch(pop)
        i = int(fitness.argmin())
        best, best_set = float(fitness[i]), pop[i].tolist()
        trace = [p.step(self.name, best_set)]
        for _ in range(self.generations):
            children = [pop[i].copy() for i in np.argsort(fitness)[: self.elite]]
            while len(children) < self.population:
                child = self._crossover(self._pick(pop, fitness, rng), self._pick(pop, fitness, rng), count, rng)
                if rng.random() < self.mutation:
                    child = self._mutate(child, m, rng)
                children.append(child)
            pop = np.array(children)
            fitness = p.variance_batch(pop)
            i = int(fitness.argmin())
            if fitness[i] < best * (1 - 1e-12):
                best, best_set = float(fitness[i]), pop[i].tolist()
                trace.append(p.step(self.name, best_set))
        return SearchResult(best_set, trace)

    def _pick(self, pop: np.ndarray, fitness: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        contenders = rng.integers(len(pop), size=self.tournament)
        return pop[contenders[fitness[contenders].argmin()]]

    @staticmethod
    def _crossover(a: np.ndarray, b: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
        common = np.intersect1d(a, b)
        rest = np.setdiff1d(np.union1d(a, b), common)
        rng.shuffle(rest)
        return np.concatenate([common, rest[: count - len(common)]])

    @staticmethod
    def _mutate(child: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
        child = child.copy()
        child[rng.integers(len(child))] = rng.choice(np.setdiff1d(np.arange(m), child))
        return child
