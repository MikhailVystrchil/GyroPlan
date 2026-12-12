from dataclasses import dataclass
from itertools import combinations
from math import comb, sqrt

import numpy as np
from loguru import logger

from src.network import Network
from src.precision import Accuracy, predict_precision
from src.precision.covariance import design_matrix
from src.precision.observations import AzimuthObs, Observation

from .update import candidate_variances, max_variance, posterior

EXHAUSTIVE_LIMIT = 200_000


@dataclass(frozen=True)
class Selection:
    """Выбранные стороны и наибольшая СКП положения пункта до и после добавления азимутов."""
    sides: list[tuple[int, int]]
    max_sigma: float
    baseline_max_sigma: float


@dataclass(frozen=True)
class Problem:
    sides: list[tuple[int, int]]
    G: np.ndarray
    Q0: np.ndarray
    w: float


def build_problem(net: Network, observations: list[Observation], accuracy: Accuracy) -> Problem:
    """Кандидаты — стороны без измеренного азимута, хотя бы один конец которых определяемый."""
    precision = predict_precision(net, observations, accuracy)
    measured = {tuple(sorted(s)) for s in net.azimuths}
    sides = [e for e in net.edges() if e not in measured]
    G = design_matrix(net, [AzimuthObs(i, j) for i, j in sides], precision.point_ids)
    useful = G.any(axis=1)
    return Problem([s for s, u in zip(sides, useful) if u], G[useful], precision.cov, 1 / accuracy.azimuth.rad**2)


def greedy(p: Problem, count: int) -> list[int]:
    """Жадный выбор: на каждом шаге добавляется сторона, дающая наименьшую наибольшую погрешность."""
    chosen: list[int] = []
    for _ in range(count):
        variances = candidate_variances(posterior(p.Q0, p.G, p.w, chosen), p.G, p.w)
        variances[chosen] = np.inf
        chosen.append(int(variances.argmin()))
    return chosen


def swap(p: Problem, count: int) -> list[int]:
    """Жадный старт и улучшение обменом: заменяем по одной стороне на лучшую, пока выигрыш есть."""
    chosen = greedy(p, count)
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
    return chosen


def exhaustive(p: Problem, count: int) -> list[int]:
    """Точный перебор всех сочетаний; диагональ Q считается через предвычисленные Q·Gᵀ и G·Q·Gᵀ."""
    if comb(len(p.sides), count) > EXHAUSTIVE_LIMIT:
        raise ValueError(f"Слишком много сочетаний: C({len(p.sides)}, {count}); используйте greedy или swap")
    QG = p.Q0 @ p.G.T
    GQG = p.G @ QG
    base = np.diag(p.Q0)
    eye = np.eye(count) / p.w

    def variance(idx: tuple[int, ...]) -> float:
        A = QG[:, idx]
        d = base - np.einsum("ik,ik->i", A @ np.linalg.inv(eye + GQG[np.ix_(idx, idx)]), A)
        return float((d[0::2] + d[1::2]).max())

    return list(min(combinations(range(len(p.sides)), count), key=variance))


METHODS = {"greedy": greedy, "swap": swap, "exhaustive": exhaustive}


def select_azimuth_sides(
    net: Network, observations: list[Observation], accuracy: Accuracy, count: int, method: str = "swap"
) -> Selection:
    """Выбирает `count` сторон для гироскопических азимутов, минимизируя наибольшую СКП положения пункта."""
    p = build_problem(net, observations, accuracy)
    chosen = METHODS[method](p, count)
    selection = Selection(
        sorted(p.sides[c] for c in chosen),
        sqrt(max_variance(posterior(p.Q0, p.G, p.w, chosen))),
        sqrt(max_variance(p.Q0)),
    )
    logger.info(
        "Выбор {} сторон ({}): максимум СКП {:.3f} → {:.3f} м", count, method, selection.baseline_max_sigma, selection.max_sigma
    )
    return selection
