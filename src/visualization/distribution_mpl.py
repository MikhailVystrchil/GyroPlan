import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.optimization import Distribution

BANDS = (0.01, 0.05, 0.10)


def plot_distribution_mpl(dists: list[Distribution], bins: int = 60) -> Figure:
    """Распределение наибольшей СКП по всем (или случайным) расстановкам и доля вариантов, близких к оптимуму."""
    fig, axes = plt.subplots(len(dists), 2, figsize=(13, 3.8 * len(dists)), squeeze=False, constrained_layout=True)
    for (ax_hist, ax_cdf), d in zip(axes, dists):
        n = len(d.sigmas)
        kind = "полный перебор" if d.exact else f"выборка {n:,}"
        ax_hist.hist(d.sigmas, bins=d.bin_count(bins), weights=np.full(n, 100 / n), color="steelblue")
        ax_hist.axvspan(d.optimum, d.optimum * 1.05, color="seagreen", alpha=0.15, label="оптимум +5 %")
        ax_hist.axvline(d.optimum, color="seagreen", linewidth=3, label=f"оптимум {d.optimum:.3f} м")
        ax_hist.axvline(d.greedy, color="royalblue", linestyle="--", label=f"жадный {d.greedy:.3f} м")
        ax_hist.axvline(np.median(d.sigmas), color="gray", linestyle=":", label=f"медиана {np.median(d.sigmas):.3f} м")
        ax_hist.set(title=f"{d.count} сторон: {d.total:,} расстановок ({kind})", xlabel="Наибольшая СКП положения, м", ylabel="Доля расстановок, %")
        ax_hist.legend(fontsize=8)

        idx = np.unique(np.round(np.geomspace(1, n, 800)).astype(int)) - 1
        ax_cdf.semilogy(d.sigmas[idx], 100 * (idx + 1) / n, color="steelblue")
        for r in BANDS:
            share = max(100 * d.share(r), 100 / n)
            ax_cdf.plot(d.optimum * (1 + r), share, "o", color="seagreen")
            ax_cdf.annotate(f"+{r:.0%}: {100 * d.share(r):.3g} %", (d.optimum * (1 + r), share), xytext=(-6, 6),
                            textcoords="offset points", ha="right", fontsize=8)
        ax_cdf.set(title="Доля расстановок не хуже x, %", xlabel="Наибольшая СКП положения, м", ylabel="Доля расстановок, %")
        ax_cdf.grid(alpha=0.3, which="both")
    fig.suptitle("Распределение точности по расстановкам гиросторон")
    return fig
