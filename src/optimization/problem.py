from dataclasses import dataclass
from functools import cached_property
from math import sqrt
from typing import Sequence

import numpy as np
from loguru import logger

from src.network import Network
from src.precision import Accuracy, predict_precision
from src.precision.covariance import design_matrix
from src.precision.observations import AzimuthObs, Observation

from .update import max_variance


@dataclass(frozen=True)
class Step:
    """Шаг поиска: этап, текущий набор сторон и наибольшая СКП положения пункта."""
    stage: str
    sides: list[tuple[int, int]]
    max_sigma: float


@dataclass(frozen=True)
class Problem:
    """Задача выбора: кандидаты-стороны, их строки коэффициентов, исходная ковариация и вес гиро-азимута."""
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

    def candidate_variances(self, chosen: Sequence[int]) -> np.ndarray:
        """Наибольшая дисперсия после добавления каждого кандидата к набору `chosen` (по одному): O(n·k·m).

        Эквивалент `candidate_variances(posterior(Q0, G, w, chosen), G, w)`, но без полного пересчёта Q и
        произведения Q·Gᵀ порядка O(n²·m): используются кэшированные Q0·Gᵀ и G·Q0·Gᵀ и поправка ранга k.
        """
        chosen = list(chosen)
        if chosen:
            A, B = self.QG[:, chosen], self.GQG[chosen, :]
            M = np.eye(len(chosen)) / self.w + self.GQG[np.ix_(chosen, chosen)]
            AM = A @ np.linalg.inv(M)
            QGs = self.QG - AM @ B
            s = np.diag(self.GQG) - np.einsum("kj,kj->j", np.linalg.solve(M, B), B)
            d = np.diag(self.Q0) - np.einsum("ik,ik->i", AM, A)
        else:
            QGs, s, d = self.QG, np.diag(self.GQG), np.diag(self.Q0)
        gain = self.w * (QGs[0::2] ** 2 + QGs[1::2] ** 2) / (1 + self.w * s)
        return ((d[0::2] + d[1::2])[:, None] - gain).max(axis=0)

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
