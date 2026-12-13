import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.optimization import Distribution

BANDS = (0.01, 0.05, 0.10)


def _ecdf(sigmas: np.ndarray, points: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """Доля вариантов не хуже x (в процентах); узлы сгущены у лучших вариантов, где доля мала."""
    idx = np.unique(np.round(np.geomspace(1, len(sigmas), points)).astype(int)) - 1
    return sigmas[idx], 100 * (idx + 1) / len(sigmas)


def plot_distribution_plotly(dists: list[Distribution], bins: int = 60) -> go.Figure:
    """Распределение наибольшей СКП по всем (или случайным) расстановкам и доля вариантов, близких к оптимуму."""
    titles = []
    for d in dists:
        kind = "полный перебор" if d.exact else f"выборка {len(d.sigmas):,}"
        titles += [f"{d.count} сторон: {d.total:,} расстановок ({kind})", "Доля расстановок не хуже x, %"]
    fig = make_subplots(rows=len(dists), cols=2, subplot_titles=titles, vertical_spacing=0.18 / len(dists))
    for n, d in enumerate(dists, start=1):
        counts, edges = np.histogram(d.sigmas, bins=d.bin_count(bins))
        fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=100 * counts / len(d.sigmas), width=np.diff(edges),
                             marker_color="steelblue", showlegend=False,
                             hovertemplate="σmax %{x:.3f} м<br>%{y:.2f} % расстановок<extra></extra>"), row=n, col=1)
        fig.add_vrect(x0=d.optimum, x1=d.optimum * 1.05, fillcolor="seagreen", opacity=0.15, line_width=0, row=n, col=1)
        fig.add_vline(x=d.optimum, line=dict(color="seagreen", width=3), annotation_text="оптимум", row=n, col=1)
        fig.add_vline(x=d.greedy, line=dict(color="royalblue", dash="dash"), annotation_text="жадный", annotation_position="bottom right", row=n, col=1)
        fig.add_vline(x=float(np.median(d.sigmas)), line=dict(color="gray", dash="dot"), row=n, col=1)

        x, y = _ecdf(d.sigmas)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="steelblue"), showlegend=False,
                                 hovertemplate="σmax ≤ %{x:.3f} м: %{y:.3g} %<extra></extra>"), row=n, col=2)
        marks = [(d.optimum * (1 + r), max(100 * d.share(r), 100 / len(d.sigmas)), f"+{r:.0%}: {100 * d.share(r):.3g} %") for r in BANDS]
        fig.add_trace(go.Scatter(x=[m[0] for m in marks], y=[m[1] for m in marks], mode="markers+text", text=[m[2] for m in marks],
                                 textposition="top left", marker=dict(color="seagreen", size=9), showlegend=False, hoverinfo="skip"), row=n, col=2)
        fig.update_yaxes(type="log", row=n, col=2)
    fig.update_xaxes(title_text="Наибольшая СКП положения, м")
    fig.update_yaxes(title_text="Доля расстановок, %")
    fig.update_layout(title="Распределение точности по расстановкам гиросторон", template="plotly_white", height=380 * len(dists), bargap=0.02)
    return fig
