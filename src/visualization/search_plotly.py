import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.network import Network
from src.optimization import SearchReport

from .common import coordinates
from .zones import zone_trace

STAGE_COLORS = {
    "start": "gray", "greedy": "royalblue", "swap": "seagreen", "exhaustive": "purple",
    "annealing": "darkorange", "genetic": "teal",
}


def _segments(pts: np.ndarray, sides: list[tuple[int, int]]) -> tuple[list, list]:
    x = [c for i, j in sides for c in (pts[i, 0], pts[j, 0], None)]
    y = [c for i, j in sides for c in (pts[i, 1], pts[j, 1], None)]
    return x, y


def plot_search_plotly(net: Network, report: SearchReport) -> go.Figure:
    """Ход поиска, эффективность относительно жадного, худшего и случайного выбора и ошибки пунктов при выбранном размещении."""
    pts, sel = coordinates(net), report.selection
    fig = make_subplots(
        rows=2, cols=2, specs=[[{}, {}], [{"colspan": 2}, None]], vertical_spacing=0.12,
        subplot_titles=("Ход поиска", "Эффективность выбора", "Ошибки пунктов при выбранном размещении сторон"),
    )

    stages = ["start"] + [s.stage for s in sel.trace]
    sigmas = [sel.baseline_max_sigma] + [s.max_sigma for s in sel.trace]
    texts = ["с имеющимися азимутами" if report.existing else "без азимутов"] + [f"{s.stage}: {s.sides}" for s in sel.trace]
    fig.add_trace(go.Scatter(
        x=list(range(len(sigmas))), y=sigmas, mode="lines+markers", line=dict(color="lightgray"),
        marker=dict(size=10, color=[STAGE_COLORS[s] for s in stages]), text=texts,
        hovertemplate="шаг %{x}<br>%{text}<br>%{y:.4f} м<extra></extra>", name="Ход поиска", showlegend=False,
    ), row=1, col=1)

    low, median, high = report.random_band.T
    k = report.counts
    fig.add_trace(go.Scatter(x=k, y=high, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=k, y=low, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(150,150,150,0.3)",
                             name="Случайный выбор, 5–95 %"), row=1, col=2)
    fig.add_trace(go.Scatter(x=k, y=median, mode="lines", line=dict(color="gray", dash="dash"), name="Случайный выбор, медиана"), row=1, col=2)
    fig.add_trace(go.Scatter(x=k, y=report.worst, mode="lines+markers", line=dict(color="firebrick", dash="dashdot"),
                             name="Худший выбор (эвристика)"), row=1, col=2)
    fig.add_trace(go.Scatter(x=k, y=report.greedy, mode="lines+markers", line=dict(color="royalblue"), name="Жадный"), row=1, col=2)
    fig.add_trace(go.Scatter(x=k, y=report.optimized, mode="lines+markers", line=dict(color="seagreen", width=3), name="Выбранный метод"), row=1, col=2)

    if report.tolerance:
        fig.add_hline(y=report.tolerance, line=dict(color="black", dash="dot"), annotation_text="допуск", row=1, col=2)

    if net.zones:
        fig.add_trace(zone_trace(net), row=2, col=1)
    side_x, side_y = _segments(pts, net.edges())
    fig.add_trace(go.Scatter(x=side_x, y=side_y, mode="lines", line=dict(color="lightgray", width=1), hoverinfo="skip", showlegend=False), row=2, col=1)
    ids, after, before = np.array(report.point_ids), report.sigma_after, report.sigma_before
    peak = int(after.argmax())
    custom = np.c_[ids, report.sigma_xy_after, after, before]
    fig.add_trace(go.Scatter(
        x=pts[ids, 0], y=pts[ids, 1], mode="markers", name="Определяемые пункты", customdata=custom,
        marker=dict(size=7, color=after, colorscale="Turbo", cmin=float(after.min()), cmax=float(before.max()),
                    showscale=True, colorbar=dict(title="СКП, м")),
        hovertemplate=(
            "Пункт %{customdata[0]:.0f}<br>σx = %{customdata[1]:.3f} м<br>σy = %{customdata[2]:.3f} м"
            "<br>σp = %{customdata[3]:.3f} м (до добавления сторон %{customdata[4]:.3f} м)<extra></extra>"
        ),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=[pts[ids[peak], 0]], y=[pts[ids[peak], 1]], mode="markers+text", text=[f"max {after[peak]:.3f} м"],
        textposition="top right", marker=dict(size=16, symbol="circle-open", line=dict(color="black", width=2)),
        name="Наибольшая СКП", hoverinfo="skip",
    ), row=2, col=1)
    if report.existing:
        old_x, old_y = _segments(pts, report.existing)
        fig.add_trace(go.Scatter(x=old_x, y=old_y, mode="lines", line=dict(color="dodgerblue", width=5),
                                 name="Ранее определённые стороны", hoverinfo="skip"), row=2, col=1)
    chosen_x, chosen_y = _segments(pts, sel.sides)
    fig.add_trace(go.Scatter(x=chosen_x, y=chosen_y, mode="lines", line=dict(color="orange", width=5), name="Добавляемые стороны", hoverinfo="skip"), row=2, col=1)
    known = sorted(net.known)
    fig.add_trace(go.Scatter(x=pts[known, 0], y=pts[known, 1], mode="markers", marker=dict(size=11, color="red", symbol="triangle-up"),
                             name="Исходные", hoverinfo="skip"), row=2, col=1)

    fig.update_xaxes(title_text="Шаг", dtick=1, row=1, col=1)
    fig.update_yaxes(title_text="Наибольшая СКП положения, м", row=1, col=1)
    fig.update_xaxes(title_text="Число добавляемых сторон с азимутом", dtick=1, row=1, col=2)
    fig.update_yaxes(title_text="Наибольшая СКП положения, м", row=1, col=2)
    fig.update_xaxes(title_text="Y (восток), м", row=2, col=1)
    fig.update_yaxes(title_text="X (север), м", scaleanchor="x3", scaleratio=1, row=2, col=1)
    fig.update_layout(title=report.summary(), template="plotly_white", height=1100)
    return fig
