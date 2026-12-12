from dataclasses import dataclass

import numpy as np
from loguru import logger

from src.network import Network

from .accuracy import Accuracy
from .observations import DistanceObs, Observation


@dataclass(frozen=True)
class Precision:
    point_ids: list[int]
    cov: np.ndarray

    @property
    def sigma_x(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov)[0::2])

    @property
    def sigma_y(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov)[1::2])

    @property
    def sigma_p(self) -> np.ndarray:
        return np.hypot(self.sigma_x, self.sigma_y)

    def ellipses(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Полуоси a >= b и азимут большой полуоси (рад) эллипсов погрешностей."""
        cxx, cyy = np.diag(self.cov)[0::2], np.diag(self.cov)[1::2]
        cxy = np.diag(self.cov, 1)[0::2]
        mean, r = (cxx + cyy) / 2, np.hypot((cxx - cyy) / 2, cxy)
        return np.sqrt(mean + r), np.sqrt(mean - r), 0.5 * np.arctan2(2 * cxy, cxx - cyy)


def design_matrix(net: Network, observations: list[Observation], point_ids: list[int]) -> np.ndarray:
    col = {p: 2 * k for k, p in enumerate(point_ids)}
    A = np.zeros((len(observations), 2 * len(point_ids)))
    for r, o in enumerate(observations):
        for p, g in o.gradient(net.points).items():
            if p in col:
                A[r, col[p] : col[p] + 2] = g
    return A


def predict_precision(net: Network, observations: list[Observation], accuracy: Accuracy) -> Precision:
    """Q = (AᵀPA)⁻¹ для параметрического способа; исходные пункты безошибочны."""
    point_ids = [i for i in range(len(net.points)) if i not in net.known]
    A = design_matrix(net, observations, point_ids)
    sigma = np.array([accuracy.distance.m if isinstance(o, DistanceObs) else accuracy.angle.rad for o in observations])
    cov = np.linalg.inv(A.T @ (A / sigma[:, None] ** 2))
    logger.info("Предрасчёт: {} измерений, {} неизвестных", *A.shape)
    return Precision(point_ids, cov)