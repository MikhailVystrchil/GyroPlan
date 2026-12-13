from math import ceil

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.optimization import StepVariants


def plot_variants_mpl(steps: list[StepVariants], bins: int = 40, columns: int = 3) -> Figure:
    """Гистограммы наибольшей СКП по всем вариантам расстановки на каждом шаге жадного алгоритма."""
    cols = min(len(steps), columns)
    rows = ceil(len(steps) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False, constrained_layout=True)
    for ax, s in zip(axes.ravel(), steps):
        ax.hist(s.sigmas, bins=s.bin_count(bins), color="steelblue")
        ax.axvline(s.best, color="seagreen", linewidth=3, label=f"выбрана {s.chosen[0]}–{s.chosen[1]}: {s.best:.3f} м")
        ax.axvline(np.median(s.sigmas), color="gray", linestyle="--", label=f"медиана {np.median(s.sigmas):.3f} м")
        ax.set(title=f"Шаг {s.step}: {len(s.sigmas)} вариантов", xlabel="Наибольшая СКП положения, м", ylabel="Число вариантов")
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(steps):]:
        ax.set_visible(False)
    fig.suptitle("Распределение точности по вариантам сторон на шагах жадного алгоритма")
    return fig
