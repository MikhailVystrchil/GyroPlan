import numpy as np
import plotly.graph_objects as go

from src.network import Network
from src.precision import Precision, SideError

from .common import azimuth_label, coordinates, ellipse_arrays, ellipse_scale, midpoints
from .zones import zone_trace

AZIMUTH_LABEL = "Стороны с дир. углом"
POINT_HOVER = (
    "Пункт %{customdata[0]:.0f}<br>σx = %{customdata[1]:.3f} м<br>σy = %{customdata[2]:.3f} м"
    "<br>σp = %{customdata[3]:.3f} м<br>a = %{customdata[4]:.3f} м, b = %{customdata[5]:.3f} м"
    "<br>азимут оси a = %{customdata[6]:.0f}°<extra></extra>"
)
HOVER_FRACTIONS = np.linspace(0, 1, 7)[1:-1]


def _segments(pts: np.ndarray, sides: list[SideError]) -> tuple[list, list]:
    """Стороны одной ломаной с разрывами (None) между ними."""
    x = [c for s in sides for c in (pts[s.i, 0], pts[s.j, 0], None)]
    y = [c for s in sides for c in (pts[s.i, 1], pts[s.j, 1], None)]
    return x, y


def _side_text(s: SideError) -> str:
    text = (
        f"Сторона {s.i}–{s.j}<br>длина = {s.length.m:.2f} м"
        f"<br>σ длины = {s.sigma_length.m:.4f} м ({s.relative})"
        f"<br>σ дир. угла (после уравнивания) = {s.sigma_azimuth.arcsec:.1f}″"
    )
    return text + ("<br><b>дир. угол измерен</b>" if s.azimuth_measured else "")


def plot_network_plotly(net: Network, precision: Precision, scale: float | None = None, labels: bool = False) -> go.Figure:
    """Интерактивная схема сети (plotly): по горизонтали Y (восток), по вертикали X (север)."""
    pts, ids, sides = coordinates(net), precision.point_ids, precision.sides
    a, b, theta = ellipse_arrays(precision)
    scale = ellipse_scale(pts, a, scale)
    marked = [s for s in sides if s.azimuth_measured]

    t = np.linspace(0, 2 * np.pi, 41)
    major, minor = a[:, None] * np.cos(t), b[:, None] * np.sin(t)
    sn, cs = np.sin(theta)[:, None], np.cos(theta)[:, None]
    gap = np.full((len(ids), 1), np.nan)
    ell_x = np.hstack([pts[ids, 0][:, None] + scale * (major * sn + minor * cs), gap]).ravel()
    ell_y = np.hstack([pts[ids, 1][:, None] + scale * (major * cs - minor * sn), gap]).ravel()

    # Невидимые маркеры вдоль сторон: на них срабатывает подсказка с погрешностями стороны.
    start, end = pts[[s.i for s in sides]][:, None, :], pts[[s.j for s in sides]][:, None, :]
    along = start + HOVER_FRACTIONS[None, :, None] * (end - start)
    side_text = np.repeat([_side_text(s) for s in sides], len(HOVER_FRACTIONS))

    custom = np.c_[ids, precision.sigma_x, precision.sigma_y, precision.sigma_p, a, b, np.degrees(theta) % 180]
    known = sorted(net.known)
    side_x, side_y = _segments(pts, sides)

    traces = [
        go.Scatter(x=side_x, y=side_y, mode="lines", line=dict(color="gray", width=1), hoverinfo="skip", name="Стороны"),
        go.Scatter(x=ell_x, y=ell_y, mode="lines", line=dict(color="green", width=1), hoverinfo="skip",
                   name=f"Эллипсы СКП (1σ), ×{scale:.0f}"),
        go.Scatter(x=along[..., 0].ravel(), y=along[..., 1].ravel(), mode="markers",
                   marker=dict(size=14, color="rgba(0,0,0,0)"), hovertext=side_text,
                   hovertemplate="%{hovertext}<extra></extra>", showlegend=False, name="Погрешности сторон"),
        go.Scatter(x=pts[ids, 0], y=pts[ids, 1], mode="markers+text" if labels else "markers",
                   text=[str(i) for i in ids] if labels else None, textposition="top right",
                   marker=dict(size=7, color=precision.sigma_p, colorscale="Turbo", showscale=True,
                               colorbar=dict(title="СКП, м")),
                   customdata=custom, hovertemplate=POINT_HOVER, name="Определяемые"),
        go.Scatter(x=pts[known, 0], y=pts[known, 1], mode="markers", marker=dict(size=12, color="red", symbol="triangle-up"),
                   text=[f"Исходный пункт {i}" for i in known], hovertemplate="%{text}<extra></extra>", name="Исходные"),
    ]
    if marked:
        marked_x, marked_y = _segments(pts, marked)
        traces.insert(1, go.Scatter(x=marked_x, y=marked_y, mode="lines", line=dict(color="orange", width=4),
                                    hoverinfo="skip", name=AZIMUTH_LABEL))
        mid = midpoints(pts, marked)
        traces.insert(2, go.Scatter(x=mid[:, 0], y=mid[:, 1], mode="text", text=[azimuth_label(s) for s in marked],
                                    textposition="top center", textfont=dict(color="darkorange"),
                                    hoverinfo="skip", showlegend=False, name="Подписи дир. углов"))
    if net.zones:
        traces.insert(0, zone_trace(net))

    fig = go.Figure(traces)
    fig.update_layout(
        title=f"Сеть: {len(net.points)} пунктов, {len(sides)} сторон",
        xaxis_title="Y (восток), м", yaxis_title="X (север), м",
        yaxis=dict(scaleanchor="x", scaleratio=1), template="plotly_white", height=800,
    )
    return fig
