from math import ceil

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.optimization import StepVariants


def plot_variants_plotly(steps: list[StepVariants], bins: int = 40, columns: int = 3) -> go.Figure:
    """Гистограммы наибольшей СКП по всем вариантам расстановки на каждом шаге жадного алгоритма."""
    cols = min(len(steps), columns)
    rows = ceil(len(steps) / cols)
    titles = [
        f"Шаг {s.step}: выбрана {s.chosen[0]}–{s.chosen[1]}<br>"
        f"{len(s.sigmas)} вариантов, лучший {s.best:.3f}, медиана {np.median(s.sigmas):.3f}, худший {s.sigmas.max():.3f} м"
        for s in steps
    ]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, vertical_spacing=0.2 / rows)
    for n, s in enumerate(steps):
        row, col = n // cols + 1, n % cols + 1
        fig.add_trace(go.Histogram(
            x=s.sigmas, nbinsx=s.bin_count(bins), marker_color="steelblue", showlegend=False,
            hovertemplate="σmax %{x:.3f} м<br>вариантов: %{y}<extra></extra>",
        ), row=row, col=col)
        fig.add_vline(x=s.best, line=dict(color="seagreen", width=3), annotation_text="выбран", row=row, col=col)
        fig.add_vline(x=float(np.median(s.sigmas)), line=dict(color="gray", dash="dash"), row=row, col=col)
    fig.update_xaxes(title_text="Наибольшая СКП положения, м")
    fig.update_yaxes(title_text="Число вариантов")
    fig.update_layout(title="Распределение точности по вариантам сторон на шагах жадного алгоритма",
                      template="plotly_white", height=420 * rows, bargap=0.05)
    for annotation in fig.layout.annotations:
        annotation.font.size = 11
    return fig
