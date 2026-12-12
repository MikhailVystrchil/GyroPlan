import numpy as np

from src.network import Network


def coordinates(net: Network) -> np.ndarray:
    """Координаты пунктов в виде (восток, север) = (Y, X) для построения схем."""
    return np.array([(p.y, p.x) for p in net.points])


def unique_edges(net: Network) -> set[tuple[int, int]]:
    return {tuple(sorted(e)) for t in net.traverses for e in zip(t, t[1:])}


def ellipse_scale(pts: np.ndarray, semi_major: np.ndarray, scale: float | None = None) -> float:
    """Масштаб эллипсов: по умолчанию наибольшая большая полуось — 2 % размера сети."""
    return scale or 0.02 * np.ptp(pts, axis=0).max() / semi_major.max()
