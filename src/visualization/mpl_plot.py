import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.figure import Figure

from src.network import Network
from src.precision import Precision

from .common import coordinates, ellipse_scale, unique_edges


def plot_network_mpl(net: Network, precision: Precision, scale: float | None = None, labels: bool = False) -> Figure:
    """Статичная схема сети (matplotlib): по горизонтали Y (восток), по вертикали X (север)."""
    pts, edges, ids = coordinates(net), unique_edges(net), precision.point_ids
    a, b, theta = precision.ellipses()
    scale = ellipse_scale(pts, a, scale)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.add_collection(LineCollection([[pts[i], pts[j]] for i, j in edges], colors="0.4", linewidths=0.8))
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
    ax.set(xlabel="Y (восток), м", ylabel="X (север), м", title=f"Сеть: {len(net.points)} пунктов, {len(edges)} сторон")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig
