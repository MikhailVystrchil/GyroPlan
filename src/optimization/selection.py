from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from math import comb, sqrt
from typing import Sequence

import numpy as np
from loguru import logger

from src.network import Network
from src.precision import Accuracy, predict_precision
from src.precision.covariance import design_matrix
from src.precision.observations import AzimuthObs, Observation

from .update import candidate_variances, max_variance, posterior

EXHAUSTIVE_LIMIT = 200_000


@dataclass(frozen=True)
class Step:
    """Шаг поиска: этап, текущий набор сторон и наибольшая СКП положения пункта."""
    stage: str
    sides: list[tuple[int, int]]
    max_sigma: float


@dataclass(frozen=True)
class Selection:
    """Выбранные стороны, наибольшая СКП до и после добавления азимутов и ход поиска."""
    sides: list[tuple[int, int]]
    max_sigma: float
    baseline_max_sigma: float
    trace: list[Step]


@dataclass(frozen=True)
class Problem:
    sides: list[tuple[int, int]]
    G: np.ndarray
    Q0: np.ndarray
    w: float
    point_ids: tuple[int, ...] = ()

    @cached_property
    def QG(self) -> np.ndarray:
        return self.Q0 @ self.G.T

    @cached_property
    def GQG(self) -> np.ndarray:
        return self.G @ self.QG

    def variance(self, idx: Sequence[int]) -> float:
        """Наибольшая дисперсия положения пункта после добавления набора idx: O(n·k²) без пересборки Q."""
        idx = list(idx)
        if not idx:
            return max_variance(self.Q0)
        A = self.QG[:, idx]
        S = np.eye(len(idx)) / self.w + self.GQG[np.ix_(idx, idx)]
        d = np.diag(self.Q0) - np.einsum("ik,ik->i", A @ np.linalg.inv(S), A)
        return float((d[0::2] + d[1::2]).max())

    def variance_batch(self, idx: np.ndarray) -> np.ndarray:
        """Наибольшая дисперсия для каждой строки idx формы (B, k): те же формулы, что в variance, но пачкой."""
        A = self.QG[:, idx]
        S = np.eye(idx.shape[1]) / self.w + self.GQG[idx[:, :, None], idx[:, None, :]]
        d = np.diag(self.Q0)[:, None] - np.einsum("nbk,bkl,nbl->nb", A, np.linalg.inv(S), A)
        return (d[0::2] + d[1::2]).max(axis=0)

    def sigma(self, idx: Sequence[int]) -> float:
        return sqrt(self.variance(idx))

    def step(self, stage: str, idx: Sequence[int]) -> Step:
        return Step(stage, sorted(self.sides[c] for c in idx), self.sigma(idx))

    def check_count(self, count: int) -> None:
        """Нельзя выбрать больше сторон, чем допустимых кандидатов (с учётом зон обрушений)."""
        if count > len(self.sides):
            raise ValueError(f"Нельзя выбрать {count} сторон: допустимых кандидатов {len(self.sides)}")


def build_problem(net: Network, observations: list[Observation], accuracy: Accuracy) -> Problem:
    """Кандидаты — стороны без измеренного азимута вне зон обрушений и не короче минимальной длины, хотя бы один конец которых определяемый."""
    precision = predict_precision(net, observations, accuracy)
    sides = net.placeable_edges()
    if net.zones or net.min_gyro_length:
        unmeasured = net.unmeasured_edges()
        logger.info(
            "Ограничения: для новых азимутов допустимо {} сторон, исключено {} (в зонах обрушений: {}, короче {:g} м: {}; возможны пересечения)",
            len(sides), len(unmeasured) - len(sides), sum(net.is_forbidden(*e) for e in unmeasured),
            net.min_gyro_length, sum(net.is_too_short(*e) for e in unmeasured),
        )
    w = 1 / accuracy.azimuth.rad**2
    ids = tuple(int(i) for i in precision.point_ids)
    if not sides:
        return Problem([], np.zeros((0, precision.cov.shape[0])), precision.cov, w, ids)
    G = design_matrix(net, [AzimuthObs(i, j) for i, j in sides], precision.point_ids)
    useful = G.any(axis=1)
    return Problem([s for s, u in zip(sides, useful) if u], G[useful], precision.cov, w, ids)


def greedy(p: Problem, count: int) -> tuple[list[int], list[Step]]:
    """Жадный выбор: на каждом шаге добавляется сторона, дающая наименьшую наибольшую погрешность."""
    chosen: list[int] = []
    trace: list[Step] = []
    for _ in range(count):
        variances = candidate_variances(posterior(p.Q0, p.G, p.w, chosen), p.G, p.w)
        variances[chosen] = np.inf
        chosen.append(int(variances.argmin()))
        trace.append(p.step("greedy", chosen))
    return chosen, trace


def swap(p: Problem, count: int) -> tuple[list[int], list[Step]]:
    """Жадный старт и улучшение обменом: заменяем по одной стороне на лучшую, пока выигрыш есть."""
    chosen, trace = greedy(p, count)
    best = max_variance(posterior(p.Q0, p.G, p.w, chosen))
    improved = True
    while improved:
        improved = False
        for pos in range(count):
            rest = chosen[:pos] + chosen[pos + 1 :]
            variances = candidate_variances(posterior(p.Q0, p.G, p.w, rest), p.G, p.w)
            variances[rest] = np.inf
            c = int(variances.argmin())
            if variances[c] < best * (1 - 1e-9):
                chosen[pos], best, improved = c, variances[c], True
                trace.append(p.step("swap", chosen))
    return chosen, trace


def exhaustive(p: Problem, count: int) -> tuple[list[int], list[Step]]:
    """Точный перебор всех сочетаний."""
    if comb(len(p.sides), count) > EXHAUSTIVE_LIMIT:
        raise ValueError(f"Слишком много сочетаний: C({len(p.sides)}, {count}); используйте greedy или swap")
    best = list(min(combinations(range(len(p.sides)), count), key=p.variance))
    return best, [p.step("exhaustive", best)]


def worst(p: Problem, count: int) -> list[int]:
    """Эвристика худшего выбора: жадно добавляем сторону, хуже всего снижающую погрешность, затем ухудшаем обменом."""
    chosen: list[int] = []
    for _ in range(count):
        variances = candidate_variances(posterior(p.Q0, p.G, p.w, chosen), p.G, p.w)
        variances[chosen] = -np.inf
        chosen.append(int(variances.argmax()))
    current = p.variance(chosen)
    improved = True
    while improved:
        improved = False
        for pos in range(count):
            rest = chosen[:pos] + chosen[pos + 1 :]
            variances = candidate_variances(posterior(p.Q0, p.G, p.w, rest), p.G, p.w)
            variances[rest] = -np.inf
            c = int(variances.argmax())
            if variances[c] > current * (1 + 1e-9):
                chosen[pos], current, improved = c, variances[c], True
    return chosen


METHODS = {"greedy": greedy, "swap": swap, "exhaustive": exhaustive}


def solve(p: Problem, count: int, method: str = "swap") -> Selection:
    p.check_count(count)
    chosen, trace = METHODS[method](p, count)
    return Selection(sorted(p.sides[c] for c in chosen), p.sigma(chosen), sqrt(max_variance(p.Q0)), trace)


def select_azimuth_sides(
    net: Network, observations: list[Observation], accuracy: Accuracy, count: int, method: str = "swap"
) -> Selection:
    """Выбирает `count` сторон для гироскопических азимутов, минимизируя наибольшую СКП положения пункта."""
    selection = solve(build_problem(net, observations, accuracy), count, method)
    logger.info(
        "Выбор {} сторон ({}): максимум СКП {:.3f} → {:.3f} м", count, method, selection.baseline_max_sigma, selection.max_sigma
    )
    return selection
