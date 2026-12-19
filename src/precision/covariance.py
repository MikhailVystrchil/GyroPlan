from dataclasses import dataclass

import numpy as np
from loguru import logger

from src.geometry import Angle, Azimuth, Direction, Distance
from src.network import Network

from .accuracy import Accuracy
from .observations import AzimuthObs, DistanceObs, Observation
from .results import ErrorEllipse, SideError


@dataclass(frozen=True)
class Precision:
    point_ids: list[int]
    cov: np.ndarray
    ellipses: list[ErrorEllipse]
    sides: list[SideError]

    @property
    def sigma_x(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov)[0::2])

    @property
    def sigma_y(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov)[1::2])

    @property
    def sigma_p(self) -> np.ndarray:
        return np.hypot(self.sigma_x, self.sigma_y)

    @property
    def labels(self) -> list[str]:
        """Подписи параметров в порядке строк матрицы: x0, y0, x1, y1, ..."""
        return [f"{axis}{p}" for p in self.point_ids for axis in "xy"]

    @property
    def correlation(self) -> np.ndarray:
        sigma = np.sqrt(np.diag(self.cov))
        return self.cov / np.outer(sigma, sigma)


def _row(gradient: dict[int, np.ndarray], col: dict[int, int], size: int) -> np.ndarray:
    """Строка производных по неизвестным координатам; исходные пункты пропускаются."""
    v = np.zeros(size)
    for p, g in gradient.items():
        if p in col:
            v[col[p] : col[p] + 2] = g
    return v


def design_matrix(net: Network, observations: list[Observation], point_ids: list[int]) -> np.ndarray:
    col, size = {p: 2 * k for k, p in enumerate(point_ids)}, 2 * len(point_ids)
    return np.array([_row(o.gradient(net.points), col, size) for o in observations]).reshape(-1, size)


def error_ellipses(point_ids: list[int], cov: np.ndarray) -> list[ErrorEllipse]:
    cxx, cyy, cxy = np.diag(cov)[0::2], np.diag(cov)[1::2], np.diag(cov, 1)[0::2]
    mean, r = (cxx + cyy) / 2, np.hypot((cxx - cyy) / 2, cxy)
    a, b, theta = np.sqrt(mean + r), np.sqrt(mean - r), 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    return [
        ErrorEllipse(p, Distance(a_), Distance(b_), Azimuth(t))
        for p, a_, b_, t in zip(point_ids, a.tolist(), b.tolist(), theta.tolist())
    ]


def side_errors(net: Network, point_ids: list[int], cov: np.ndarray) -> list[SideError]:
    """Погрешности длины и дирекционного угла каждой стороны сети: σ² = g Q gᵀ."""
    col, size = {p: 2 * k for k, p in enumerate(point_ids)}, 2 * len(point_ids)

    def sigma(obs: DistanceObs | AzimuthObs) -> float:
        g = _row(obs.gradient(net.points), col, size)
        return float(np.sqrt(g @ cov @ g))

    measured = {tuple(sorted(s)) for s in net.azimuths}
    return [
        SideError(
            i, j,
            Direction(net.points[i], net.points[j]).distance,
            Distance(sigma(DistanceObs(i, j))),
            Angle(sigma(AzimuthObs(i, j))),
            (i, j) in measured,
        )
        for i, j in net.edges()
    ]


def predict_precision(net: Network, observations: list[Observation], accuracy: Accuracy) -> Precision:
    """Q = (AᵀPA)⁻¹ для параметрического способа; исходные пункты безошибочны."""
    point_ids = [i for i in range(len(net.points)) if i not in net.known]
    A = design_matrix(net, observations, point_ids)
    sigma = np.array([accuracy.sigma(o) for o in observations])
    cov = np.linalg.inv(A.T @ (A / sigma[:, None] ** 2))
    logger.info("Предрасчёт: {} измерений, {} неизвестных", *A.shape)
    return Precision(point_ids, cov, error_ellipses(point_ids, cov), side_errors(net, point_ids, cov))
