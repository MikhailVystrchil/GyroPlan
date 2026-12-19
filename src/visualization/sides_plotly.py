import numpy as np
import plotly.graph_objects as go

from src.network import Network

from .common import coordinates
from .zones import zone_trace

HOVER_POINTS = 7  # невидимых маркеров на каждой стороне, на которых срабатывает подсказка


def plot_sides_plotly(net: Network, font_size: int = 28) -> go.Figure:
    """Схема сети: при наведении на сторону показаны только номера её пунктов («i–j») крупным шрифтом."""
    pts, edges = coordinates(net), net.edges()
    first, last = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    start, end = pts[first][:, None, :], pts[last][:, None, :]
    fractions = np.linspace(0, 1, HOVER_POINTS + 2)[1:-1]
    along = start + fractions[None, :, None] * (end - start)
    labels = np.repeat([f"{i}–{j}" for i, j in edges], HOVER_POINTS)

    line_x = [c for i, j in edges for c in (pts[i, 0], pts[j, 0], None)]
    line_y = [c for i, j in edges for c in (pts[i, 1], pts[j, 1], None)]
    known = sorted(net.known)
    traces = [
        go.Scatter(x=line_x, y=line_y, mode="lines", line=dict(color="gray", width=1.5), hoverinfo="skip", name="Стороны"),
        go.Scatter(
            x=along[..., 0].ravel(), y=along[..., 1].ravel(), mode="markers", marker=dict(size=16, color="rgba(0,0,0,0)"),
            text=labels, hovertemplate="%{text}<extra></extra>", showlegend=False, name="Номера пунктов стороны",
        ),
        go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", marker=dict(size=4, color="dimgray"), hoverinfo="skip", name="Пункты"),
        go.Scatter(x=pts[known, 0], y=pts[known, 1], mode="markers", marker=dict(size=12, color="red", symbol="triangle-up"),
                   hoverinfo="skip", name="Исходные"),
    ]
    if net.zones:
        traces.insert(0, zone_trace(net))

    fig = go.Figure(traces)
    fig.update_layout(
        title=f"Стороны сети: {len(net.points)} пунктов, {len(edges)} сторон",
        xaxis_title="Y (восток), м", yaxis_title="X (север), м", yaxis=dict(scaleanchor="x", scaleratio=1),
        template="plotly_white", height=800, hoverdistance=25,
        hoverlabel=dict(font=dict(size=font_size), bgcolor="white", bordercolor="black"),
    )
    return fig
