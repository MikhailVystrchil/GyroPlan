import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from src.network import Network


def plot_network(net: Network, labels: bool = False) -> Figure:
    """Рисует сеть: на горизонтали Y (восток), на вертикали X (север)."""
    def xy(i: int) -> tuple[float, float]:
        return net.points[i].y, net.points[i].x

    fig, ax = plt.subplots(figsize=(10, 8))
    edges = {tuple(sorted(e)) for t in net.traverses for e in zip(t, t[1:])}
    ax.add_collection(LineCollection([[xy(a), xy(b)] for a, b in edges], colors="0.4", linewidths=0.8))
    ax.scatter(*zip(*map(xy, range(len(net.points)))), s=6, color="tab:blue", label="Определяемые")
    ax.scatter(*zip(*map(xy, sorted(net.known))), s=70, marker="^", color="tab:red", zorder=3, label="Исходные")
    if labels:
        for i in range(len(net.points)):
            ax.annotate(str(i), xy(i), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set(xlabel="Y (восток), м", ylabel="X (север), м", title=f"Сеть: {len(net.points)} пунктов, {len(edges)} сторон")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig
