import numpy as np
import plotly.graph_objects as go
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch, Polygon

from src.network import Network

ZONE_LABEL = "Зоны обрушений"
ZONE_COLOR = "crimson"
ZONE_ALPHA = 0.12


def zone_outlines(net: Network) -> list[np.ndarray]:
    """Замкнутые контуры зон в виде (восток, север) = (Y, X), первая вершина повторена в конце."""
    rings = []
    for zone in net.zones:
        ring = np.array([(y, x) for x, y in zone.vertices])
        rings.append(np.vstack([ring, ring[:1]]))
    return rings


def zone_trace(net: Network) -> go.Scatter:
    """Один след plotly для всех зон: контур пунктиром и полупрозрачная заливка."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    for ring in zone_outlines(net):
        xs += [*ring[:, 0].tolist(), None]
        ys += [*ring[:, 1].tolist(), None]
    r, g, b, _ = to_rgba(ZONE_COLOR)
    return go.Scatter(
        x=xs, y=ys, mode="lines", fill="toself", fillcolor=f"rgba({r * 255:.0f},{g * 255:.0f},{b * 255:.0f},{ZONE_ALPHA})",
        line=dict(color=ZONE_COLOR, width=2, dash="dash"), name=ZONE_LABEL, hoverinfo="skip",
    )


def zone_handle() -> Patch:
    """Элемент легенды matplotlib для зон обрушений."""
    return Patch(facecolor=to_rgba(ZONE_COLOR, ZONE_ALPHA), edgecolor=ZONE_COLOR, linestyle="--", label=ZONE_LABEL)


def draw_zones(ax: Axes, net: Network) -> None:
    """Рисует зоны обрушений на осях matplotlib; подпись в легенде — у первой зоны."""
    for n, ring in enumerate(zone_outlines(net)):
        ax.add_patch(Polygon(
            ring, closed=True, facecolor=to_rgba(ZONE_COLOR, ZONE_ALPHA), edgecolor=ZONE_COLOR,
            linestyle="--", linewidth=1.5, zorder=0, label=ZONE_LABEL if n == 0 else None,
        ))
