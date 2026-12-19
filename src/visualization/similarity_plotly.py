from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.experts import STATUSES, Expert, OverallPair, PairSimilarity, overall_pairs

COLORS = {"студент": "#1f77b4", "инженер": "#2ca02c", "ктн": "#d62728", "дтн": "#9467bd"}
OVERALL = "overall"


def cluster_order(distances: np.ndarray) -> list[int]:
    """Порядок объектов по иерархической кластеризации (средняя связь): похожие оказываются рядом."""
    n = len(distances)
    clusters = [[i] for i in range(n)]
    while len(clusters) > 1:
        best, pair = np.inf, (0, 1)
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                value = float(np.mean([distances[i, j] for i in clusters[a] for j in clusters[b]]))
                if value < best:
                    best, pair = value, (a, b)
        a, b = pair
        merged = clusters[a] + clusters[b]
        clusters = [c for k, c in enumerate(clusters) if k not in pair] + [merged]
    return clusters[0] if clusters else []


def classical_mds(distances: np.ndarray) -> np.ndarray:
    """Классическое многомерное шкалирование: координаты на плоскости, сохраняющие расстояния наилучшим образом."""
    n = len(distances)
    if n == 1:
        return np.zeros((1, 2))
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (distances**2) @ centering
    values, vectors = np.linalg.eigh(gram)
    top = np.argsort(values)[::-1][:2]
    scale = np.sqrt(np.clip(values[top], 0, None))
    coordinates = vectors[:, top] * scale
    return coordinates if coordinates.shape[1] == 2 else np.hstack([coordinates, np.zeros((n, 1))])


def _unique_names(experts: Sequence[Expert]) -> dict[str, str]:
    """Подписи экспертов; при совпадении имён добавляется имя файла."""
    names = [e.name for e in experts]
    return {e.file: (f"{e.name} [{e.file}]" if names.count(e.name) > 1 else e.name) for e in experts}


def _colored(label: str, status: str) -> str:
    return f'<span style="color:{COLORS.get(status, "gray")}">{label}</span>'


def _mode(experts: Sequence[Expert], pairs: Mapping[tuple[str, str], object], overall: bool) -> dict:
    """Матрица расстояний, порядок кластеризации и данные для подсказок для одного режима."""
    members = [e for e in experts if any(e.file in key for key in pairs)]
    if not members:
        return {}
    position = {e.file: i for i, e in enumerate(members)}
    n = len(members)
    matrix = np.full((n, n), np.nan)
    extra = np.empty((n, n, 3), dtype=object)
    extra[:] = None
    for (a, b), pair in pairs.items():
        i, j = position[a], position[b]
        matrix[i, j] = matrix[j, i] = pair.distance
        third = len(pair.counts) if overall else pair.common
        for u, v in ((i, j), (j, i)):
            extra[u, v] = [pair.shift, pair.quality_gap, third]
    filled = np.where(np.isnan(matrix), np.nanmax(matrix) if np.isfinite(matrix).any() else 0.0, matrix)
    np.fill_diagonal(filled, 0.0)
    order = cluster_order(filled)
    return {"members": members, "matrix": matrix, "filled": filled, "extra": extra, "order": order}


def plot_similarity_plotly(
    experts: Sequence[Expert], similarities: Mapping[int, Sequence[PairSimilarity]], overall: Sequence[OverallPair] | None = None,
) -> go.Figure:
    """Сходство решений экспертов по объединённому расстоянию (сдвиг сторон и качество): матрица и карта.

    Слева — матрица расстояний с экспертами, упорядоченными по иерархической кластеризации (имена окрашены по статусу);
    справа — карта: расстояния на плоскости (многомерное шкалирование), ближайшая пара соединена красной линией.
    Выпадающий список переключает сводку по всем вариантам и отдельные варианты на 5, 10, 15 сторон.
    """
    overall = list(overall) if overall is not None else overall_pairs(dict(similarities))
    modes = []
    if overall:
        pairs = {(o.first.file, o.second.file): o for o in overall}
        modes.append((OVERALL, "все варианты (среднее)", pairs, True))
    for count, items in similarities.items():
        if items:
            modes.append((str(count), f"{count} сторон", {(p.first.file, p.second.file): p for p in items}, False))
    modes = [(key, label, pairs, flag) for key, label, pairs, flag in modes if pairs]
    if not modes:
        raise ValueError("Нет пар экспертов для построения сходства")

    names = _unique_names(experts)
    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.12,
        subplot_titles=("Матрица расстояний (эксперты упорядочены по кластерам)", "Карта сходства (ближе — похожее)"),
    )
    layouts, trace_groups = [], []
    for key, label, pairs, flag in modes:
        data = _mode(experts, pairs, flag)
        members, order = data["members"], data["order"]
        ordered = [members[i] for i in order]
        labels = [names[e.file] for e in ordered]
        z = data["matrix"][np.ix_(order, order)]
        custom = data["extra"][np.ix_(order, order)]
        third = "общих вариантов" if flag else "общих сторон"
        heat = go.Heatmap(
            x=labels, y=labels, z=z, customdata=custom, colorscale="Viridis_r", visible=False, xgap=2, ygap=2,
            colorbar=dict(title="расстояние", len=0.8, x=0.52, thickness=14), texttemplate="%{z:.1f}", textfont=dict(size=10),
            hovertemplate=(
                "<b>%{y}</b> — <b>%{x}</b><br>расстояние %{z:.2f}<br>сдвиг сторон %{customdata[0]:.0f} м"
                f"<br>разница качества %{{customdata[1]:.1%}}<br>{third}: %{{customdata[2]}}<extra></extra>"
            ),
        )
        xy = classical_mds(data["filled"])[order]
        finite = np.where(np.isnan(z), np.inf, z)
        np.fill_diagonal(finite, np.inf)
        i, j = np.unravel_index(finite.argmin(), finite.shape)
        points = go.Scatter(
            x=xy[:, 0], y=xy[:, 1], mode="markers+text", text=labels, textposition="top center", visible=False,
            marker=dict(size=16, color=[COLORS.get(e.status, "gray") for e in ordered], line=dict(width=2, color="white")),
            customdata=[[e.status, e.specialty] for e in ordered], showlegend=False,
            hovertemplate="<b>%{text}</b><br>%{customdata[0]}, %{customdata[1]}<extra></extra>",
        )
        link = go.Scatter(
            x=[xy[i, 0], xy[j, 0]], y=[xy[i, 1], xy[j, 1]], mode="lines", visible=False, showlegend=False,
            line=dict(color="crimson", width=3, dash="dot"), hoverinfo="skip",
        )
        best = z[i, j]
        title = f"Сходство решений экспертов: {label}"
        if np.isfinite(best):
            title += f" — ближайшая пара: {labels[i]} и {labels[j]} (расстояние {best:.2f})"
        axis = dict(
            tickmode="array", tickvals=labels, ticktext=[_colored(text, e.status) for text, e in zip(labels, ordered)],
        )
        layouts.append({"title": title, "xaxis.tickvals": axis["tickvals"], "xaxis.ticktext": axis["ticktext"],
                        "yaxis.tickvals": axis["tickvals"], "yaxis.ticktext": axis["ticktext"]})
        trace_groups.append((heat, points, link))

    for heat, points, link in trace_groups:
        fig.add_trace(heat, row=1, col=1)
        fig.add_trace(points, row=1, col=2)
        fig.add_trace(link, row=1, col=2)
    for status in STATUSES:
        if any(e.status == status for e in experts):
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers", name=status, marker=dict(size=12, color=COLORS[status]), hoverinfo="skip",
            ), row=1, col=2)
    static = len(fig.data) - 3 * len(trace_groups)

    def visibility(index: int) -> list[bool]:
        shown = [k // 3 == index for k in range(3 * len(trace_groups))]
        return shown + [True] * static

    buttons = [
        dict(label=label, method="update", args=[{"visible": visibility(index)}, layouts[index]])
        for index, (_, label, _, _) in enumerate(modes)
    ]
    for k, shown in enumerate(visibility(0)[: 3 * len(trace_groups)]):
        fig.data[k].visible = shown
    fig.update_layout(
        layouts[0], template="plotly_white", height=760, font=dict(size=13), legend_title_text="Статус эксперта",
        updatemenus=[dict(buttons=buttons, direction="down", x=0.0, y=1.14, xanchor="left", yanchor="top")],
        margin=dict(l=40, r=40, t=120, b=40),
    )
    fig.update_xaxes(showgrid=False, tickangle=-45, row=1, col=1)
    fig.update_yaxes(showgrid=False, autorange="reversed", row=1, col=1)
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, row=1, col=2)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x2", row=1, col=2)
    return fig
