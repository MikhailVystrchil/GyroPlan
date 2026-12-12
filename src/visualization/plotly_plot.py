import numpy as np
import plotly.graph_objects as go

from src.network import Network
from src.precision import Precision

from .common import coordinates, ellipse_scale, unique_edges

HOVER = (
    "Пункт %{customdata[0]:.0f}<br>σx = %{customdata[1]:.3f} м<br>σy = %{customdata[2]:.3f} м"
    "<br>σp = %{customdata[3]:.3f} м<br>a = %{customdata[4]:.3f} м, b = %{customdata[5]:.3f} м"
    "<br>азимут оси a = %{customdata[6]:.0f}°<extra></extra>"
)


def plot_network_plotly(net: Network, precision: Precision, scale: float | None = None, labels: bool = False) -> go.Figure:
    """Интерактивная схема сети (plotly): по горизонтали Y (восток), по вертикали X (север)."""
    pts, edges, ids = coordinates(net), unique_edges(net), precision.point_ids
    a, b, theta = precision.ellipses()
    scale = ellipse_scale(pts, a, scale)

    edge_x = [c for i, j in edges for c in (pts[i, 0], pts[j, 0], None)]
    edge_y = [c for i, j in edges for c in (pts[i, 1], pts[j, 1], None)]

    t = np.linspace(0, 2 * np.pi, 41)
    major, minor = a[:, None] * np.cos(t), b[:, None] * np.sin(t)
    s, c = np.sin(theta)[:, None], np.cos(theta)[:, None]
    gap = np.full((len(ids), 1), np.nan)
    ell_x = np.hstack([pts[ids, 0][:, None] + scale * (major * s + minor * c), gap]).ravel()
    ell_y = np.hstack([pts[ids, 1][:, None] + scale * (major * c - minor * s), gap]).ravel()

    custom = np.c_[ids, precision.sigma_x, precision.sigma_y, precision.sigma_p, a, b, np.degrees(theta) % 180]
    known = sorted(net.known)

    fig = go.Figure([
        go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="gray", width=1), hoverinfo="skip", name="Стороны"),
        go.Scatter(x=ell_x, y=ell_y, mode="lines", line=dict(color="green", width=1), hoverinfo="skip",
                   name=f"Эллипсы СКП (1σ), ×{scale:.0f}"),
        go.Scatter(x=pts[ids, 0], y=pts[ids, 1], mode="markers+text" if labels else "markers",
                   text=[str(i) for i in ids] if labels else None, textposition="top right",
                   marker=dict(size=7, color=precision.sigma_p, colorscale="Turbo", showscale=True,
                               colorbar=dict(title="СКП, м")),
                   customdata=custom, hovertemplate=HOVER, name="Определяемые"),
        go.Scatter(x=pts[known, 0], y=pts[known, 1], mode="markers", marker=dict(size=12, color="red", symbol="triangle-up"),
                   text=[f"Исходный пункт {i}" for i in known], hovertemplate="%{text}<extra></extra>", name="Исходные"),
    ])
    fig.update_layout(
        title=f"Сеть: {len(net.points)} пунктов, {len(edges)} сторон",
        xaxis_title="Y (восток), м", yaxis_title="X (север), м",
        yaxis=dict(scaleanchor="x", scaleratio=1), template="plotly_white", height=800,
    )
    return fig
