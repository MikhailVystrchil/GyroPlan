import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from src.network import Network
from src.optimization import SearchReport

from .common import coordinates

STAGE_COLORS = {"start": "gray", "greedy": "royalblue", "swap": "seagreen", "exhaustive": "purple"}


def plot_search_mpl(net: Network, report: SearchReport) -> Figure:
    """Ход поиска, эффективность относительно жадного и случайного выбора и ошибки пунктов при выбранном размещении."""
    pts, sel = coordinates(net), report.selection
    fig = plt.figure(figsize=(13, 11), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.4])
    ax_steps, ax_eff, ax_map = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])

    stages = ["start"] + [s.stage for s in sel.trace]
    sigmas = [sel.baseline_max_sigma] + [s.max_sigma for s in sel.trace]
    ax_steps.plot(sigmas, color="lightgray", zorder=1)
    ax_steps.scatter(range(len(sigmas)), sigmas, c=[STAGE_COLORS[s] for s in stages], s=50, zorder=2)
    for n, (stage, sigma) in enumerate(zip(stages, sigmas)):
        ax_steps.annotate(stage, (n, sigma), xytext=(4, 6), textcoords="offset points", fontsize=7)
    ax_steps.set(title="Ход поиска", xlabel="Шаг", ylabel="Наибольшая СКП положения, м")
    ax_steps.grid(alpha=0.3)

    low, median, high = report.random_band.T
    ax_eff.fill_between(report.counts, low, high, color="gray", alpha=0.3, label="Случайный выбор, 5–95 %")
    ax_eff.plot(report.counts, median, "--", color="gray", label="Случайный выбор, медиана")
    ax_eff.plot(report.counts, report.greedy, "o-", color="royalblue", label="Жадный")
    ax_eff.plot(report.counts, report.optimized, "o-", color="seagreen", linewidth=3, label="Выбранный метод")
    if report.tolerance:
        ax_eff.axhline(report.tolerance, color="crimson", linestyle=":", label="Допуск")
    ax_eff.set(title="Эффективность выбора", xlabel="Число сторон с азимутом", ylabel="Наибольшая СКП положения, м")
    ax_eff.set_xticks(report.counts)
    ax_eff.grid(alpha=0.3)
    ax_eff.legend()

    ax_map.add_collection(LineCollection([[pts[i], pts[j]] for i, j in net.edges()], colors="0.8", linewidths=0.8))
    ids, after, before = np.array(report.point_ids), report.sigma_after, report.sigma_before
    sc = ax_map.scatter(*pts[ids].T, c=after, cmap="turbo", vmin=after.min(), vmax=before.max(), s=22, zorder=2)
    fig.colorbar(sc, ax=ax_map, label="СКП положения пункта, м", shrink=0.8)
    worst = int(after.argmax())
    ax_map.scatter(*pts[ids[worst]], s=180, facecolors="none", edgecolors="black", linewidths=2, zorder=5)
    ax_map.annotate(f"max {after[worst]:.3f} м", pts[ids[worst]], xytext=(8, 8), textcoords="offset points", fontsize=9)
    ax_map.add_collection(LineCollection([[pts[i], pts[j]] for i, j in sel.sides], colors="tab:orange", linewidths=4, zorder=3))
    for i, j in sel.sides:
        ax_map.annotate(f"{i}–{j}", (pts[i] + pts[j]) / 2, fontsize=8, color="darkorange", xytext=(0, 8), textcoords="offset points", ha="center")
    ax_map.scatter(*pts[sorted(net.known)].T, s=70, marker="^", color="tab:red", zorder=4)
    ax_map.set(title="Ошибки пунктов при выбранном размещении сторон", xlabel="Y (восток), м", ylabel="X (север), м", aspect="equal")
    ax_map.autoscale()
    fig.suptitle(report.summary())
    return fig
