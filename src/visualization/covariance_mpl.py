import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.precision import Precision

from .common import covariance_matrix

MAX_TICKS = 30


def plot_covariance_mpl(precision: Precision, normalize: bool = True) -> Figure:
    """Матрица корреляций (или ковариаций) координат: строки и столбцы — x, y каждого пункта."""
    z, label = covariance_matrix(precision, normalize)
    lim = np.abs(z).max()
    step = max(1, len(precision.point_ids) // MAX_TICKS)
    positions = 2 * np.arange(0, len(precision.point_ids), step) + 0.5
    ticks = [str(p) for p in precision.point_ids[::step]]

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(z, cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=ax, label=label, shrink=0.8)
    ax.set_xticks(positions, ticks, rotation=90, fontsize=6)
    ax.set_yticks(positions, ticks, fontsize=6)
    ax.set(xlabel="Пункт (x, y)", ylabel="Пункт (x, y)", title=f"{label}: координаты определяемых пунктов")
    return fig
