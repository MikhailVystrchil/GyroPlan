import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.figure import Figure

from src.network import Network
from src.precision import Precision


def plot_network(net: Network, precision: Precision | None = None, scale: float | None = None, labels: bool = False) -> Figure:
    """Рисует сеть: на горизонтали Y (восток), на вертикали X (север).

    Эллипсы погрешностей (1σ) увеличены в `scale` раз; по умолчанию масштаб
    подбирается так, чтобы наибольшая большая полуось была 2 % размера сети.
    """
    def xy(i: int) -> tuple[float, float]:
        return net.points[i].y, net.points[i].x

    fig, ax = plt.subplots(figsize=(10, 8))
    edges = {tuple(sorted(e)) for t in net.traverses for e in zip(t, t[1:])}
    ax.add_collection(LineCollection([[xy(a), xy(b)] for a, b in edges], colors="0.4", linewidths=0.8))
    ax.scatter(*zip(*map(xy, range(len(net.points)))), s=6, color="tab:blue", label="Определяемые")
    ax.scatter(*zip(*map(xy, sorted(net.known))), s=70, marker="^", color="tab:red", zorder=3, label="Исходные")
    if precision is not None:
        a, b, theta = precision.ellipses()
        extent = np.ptp([xy(i) for i in range(len(net.points))], axis=0).max()
        scale = scale or 0.02 * extent / a.max()
        ax.add_collection(EllipseCollection(
            2 * a * scale, 2 * b * scale, 90 - np.degrees(theta), units="xy",
            offsets=[xy(i) for i in precision.point_ids], offset_transform=ax.transData,
            facecolors="none", edgecolors="tab:green", linewidths=1, zorder=2,
        ))
        ax.plot([], [], color="tab:green", label=f"Эллипсы СКП (1σ), ×{scale:.0f}")
    if labels:
        for i in range(len(net.points)):
            ax.annotate(str(i), xy(i), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set(xlabel="Y (восток), м", ylabel="X (север), м", title=f"Сеть: {len(net.points)} пунктов, {len(edges)} сторон")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig