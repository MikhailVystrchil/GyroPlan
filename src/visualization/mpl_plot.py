import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.figure import Figure

from src.network import Network
from src.precision import Precision

from .common import azimuth_label, coordinates, ellipse_arrays, ellipse_scale, midpoints
from .zones import draw_zones

AZIMUTH_LABEL = "Стороны с дир. углом"


def plot_network_mpl(net: Network, precision: Precision, scale: float | None = None, labels: bool = False) -> Figure:
    """Статичная схема сети (matplotlib): по горизонтали Y (восток), по вертикали X (север)."""
    pts, ids = coordinates(net), precision.point_ids
    a, b, theta = ellipse_arrays(precision)
    scale = ellipse_scale(pts, a, scale)
    marked = [s for s in precision.sides if s.azimuth_measured]

    fig, ax = plt.subplots(figsize=(10, 8))
    draw_zones(ax, net)
    ax.add_collection(LineCollection([[pts[s.i], pts[s.j]] for s in precision.sides], colors="0.4", linewidths=0.8))
    if marked:
        ax.add_collection(LineCollection([[pts[s.i], pts[s.j]] for s in marked], colors="tab:orange", linewidths=3, zorder=1))
        ax.plot([], [], color="tab:orange", linewidth=3, label=AZIMUTH_LABEL)
        for s, mid in zip(marked, midpoints(pts, marked)):
            ax.annotate(azimuth_label(s), mid, fontsize=8, color="darkorange", ha="center", xytext=(0, 6),
                        textcoords="offset points", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    sc = ax.scatter(*pts[ids].T, s=10, c=precision.sigma_p, cmap="turbo", label="Определяемые")
    fig.colorbar(sc, ax=ax, label="СКП, м", shrink=0.8)
    ax.scatter(*pts[sorted(net.known)].T, s=70, marker="^", color="tab:red", zorder=3, label="Исходные")
    ax.add_collection(EllipseCollection(
        2 * a * scale, 2 * b * scale, 90 - np.degrees(theta), units="xy",
        offsets=pts[ids], offset_transform=ax.transData,
        facecolors="none", edgecolors="tab:green", linewidths=1, zorder=2,
    ))
    ax.plot([], [], color="tab:green", label=f"Эллипсы СКП (1σ), ×{scale:.0f}")
    if labels:
        for i in ids:
            ax.annotate(str(i), pts[i], fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set(xlabel="Y (восток), м", ylabel="X (север), м", title=f"Сеть: {len(net.points)} пунктов, {len(precision.sides)} сторон")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig
