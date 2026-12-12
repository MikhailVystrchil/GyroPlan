import numpy as np

from src.network import Network
from src.precision import Precision, SideError


def coordinates(net: Network) -> np.ndarray:
    """Координаты пунктов в виде (восток, север) = (Y, X) для построения схем."""
    return np.array([(p.y, p.x) for p in net.points])


def ellipse_arrays(precision: Precision) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Полуоси a, b (м) и азимуты больших полуосей (рад) всех эллипсов."""
    e = precision.ellipses
    return (
        np.array([x.a.m for x in e]),
        np.array([x.b.m for x in e]),
        np.array([x.azimuth.rad for x in e]),
    )


def ellipse_scale(pts: np.ndarray, semi_major: np.ndarray, scale: float | None = None) -> float:
    """Масштаб эллипсов: по умолчанию наибольшая большая полуось — 2 % размера сети."""
    return scale or 0.02 * np.ptp(pts, axis=0).max() / semi_major.max()


def azimuth_label(side: SideError) -> str:
    """Подпись стороны с измеренным дирекционным углом: СКП после уравнивания."""
    return f"σα = {side.sigma_azimuth.arcsec:.1f}″"


def midpoints(pts: np.ndarray, sides: list[SideError]) -> np.ndarray:
    return np.array([(pts[s.i] + pts[s.j]) / 2 for s in sides]).reshape(-1, 2)


def covariance_matrix(precision: Precision, normalize: bool = True) -> tuple[np.ndarray, str]:
    """Матрица для отображения (корреляционная или ковариационная) и подпись цветовой шкалы."""
    return (precision.correlation, "Корреляция") if normalize else (precision.cov, "Ковариация, м²")
