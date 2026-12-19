from collections.abc import Sequence

import numpy as np

from .model import COUNTS, Expert, Side

KM2 = 1e6  # м² в км²
MODES = (*COUNTS, None)  # None — все варианты вместе


def mode_label(count: int | None) -> str:
    return "все стороны" if count is None else f"{count} сторон"


def side_midpoints(pts: np.ndarray, sides: Sequence[Side]) -> np.ndarray:
    """Середины сторон (восток, север) по координатам пунктов `pts`."""
    return np.array([(pts[i] + pts[j]) / 2 for i, j in sides]).reshape(-1, 2)


def default_bandwidth(pts: np.ndarray, share: float = 0.04) -> float:
    """Радиус близости по умолчанию: доля наибольшего размера сети, м."""
    return share * float(np.ptp(pts, axis=0).max())


def grid_axes(pts: np.ndarray, bandwidth: float, cells: int = 220) -> tuple[np.ndarray, np.ndarray]:
    """Оси сетки: габарит сети с запасом в 1,5 радиуса близости, `cells` ячеек по большему размеру."""
    margin = 1.5 * bandwidth
    low, high = pts.min(axis=0) - margin, pts.max(axis=0) + margin
    step = float((high - low).max()) / cells
    return np.arange(low[0], high[0] + step, step), np.arange(low[1], high[1] + step, step)


def gaussian_density(points: np.ndarray, weights: np.ndarray, xs: np.ndarray, ys: np.ndarray, bandwidth: float) -> np.ndarray:
    """Сумма гауссовых ядер на сетке (ny, nx), плотность на м²: масса ядра равна его весу."""
    norm = bandwidth * np.sqrt(2 * np.pi)
    gx = np.exp(-0.5 * ((xs[None, :] - points[:, [0]]) / bandwidth) ** 2) / norm
    gy = np.exp(-0.5 * ((ys[None, :] - points[:, [1]]) / bandwidth) ** 2) / norm
    return (gy * weights[:, None]).T @ gx


def choice_points(pts: np.ndarray, experts: Sequence[Expert], count: int | None) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Середины выбранных сторон, их веса и число экспертов; None, если вариант никто не давал.

    Для варианта на `count` сторон вес каждой стороны 1/N (N — число экспертов варианта), масса равна `count`.
    При `count=None` объединяются все варианты (5, 10, 15), каждый нормирован отдельно: масса равна сумме их размеров.
    """
    counts = COUNTS if count is None else (count,)
    mids, weights, people = [], [], set()
    for c in counts:
        given = [e for e in experts if e.gave(c)]
        for e in given:
            mids.append(side_midpoints(pts, e.sides[c]))
            weights.append(np.full(len(e.sides[c]), 1 / len(given)))
            people.add(e.file)
    if not mids:
        return None
    return np.vstack(mids), np.concatenate(weights), len(people)


def choice_density(
    pts: np.ndarray, experts: Sequence[Expert], count: int | None, xs: np.ndarray, ys: np.ndarray, bandwidth: float,
) -> tuple[np.ndarray, int] | None:
    """Плотность выбора (сторон на км²) и число экспертов; None, если вариант никто не давал."""
    found = choice_points(pts, experts, count)
    if found is None:
        return None
    mids, weights, people = found
    return gaussian_density(mids, weights, xs, ys, bandwidth) * KM2, people
