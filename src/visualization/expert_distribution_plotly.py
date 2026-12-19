from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.experts import STATUSES, Evaluation, ExpertResult
from src.optimization import Distribution

COLORS = {"студент": "#1f77b4", "инженер": "#2ca02c", "ктн": "#d62728", "дтн": "#9467bd"}
LANE = 0.08  # высота полосы одного статуса под гистограммой, в долях максимума гистограммы


def _hover(result: ExpertResult) -> str:
    e = result.expert
    lines = [f"<b>{e.name}</b>", f"{e.status}, {e.specialty}", f"СКП {result.sigma:.4f} м, место {result.rank}"]
    if result.gap is not None:
        lines.append(f"к оптимизатору {result.gap:+.1%}")
    if result.better_than_random is not None:
        lines.append(f"лучше {result.better_than_random:.0%} случайных расстановок")
    return "<br>".join(lines)


def plot_expert_distribution_plotly(
    evaluations: Sequence[Evaluation], distributions: Mapping[int, Distribution | None], bins: int = 60,
) -> go.Figure:
    """Ошибки экспертов на фоне распределения всех возможных решений по каждому числу сторон.

    Слева — гистограмма наибольшей СКП по всем (или случайным) расстановкам, под ней полосы экспертов по статусам;
    справа — доля расстановок не хуже x, на которой эксперт стоит в точке своей СКП (чем ниже, тем он лучше большинства
    случайных решений). Зелёная пунктирная линия — лучший результат оптимизатора.
    """
    rows = [(ev, distributions[ev.count]) for ev in evaluations if distributions.get(ev.count) is not None]
    if not rows:
        raise ValueError("Нет распределения расстановок ни для одного варианта экспертов")
    titles = []
    for _, dist in rows:
        kind = "полный перебор" if dist.exact else f"выборка {len(dist.sigmas):,}"
        titles += [f"{dist.count} сторон: {dist.total:,} расстановок ({kind})", "Доля расстановок не хуже x, %"]
    fig = make_subplots(rows=len(rows), cols=2, subplot_titles=titles, vertical_spacing=0.2 / len(rows), horizontal_spacing=0.08)

    shown: set[str] = set()
    for n, (evaluation, dist) in enumerate(rows, start=1):
        sigmas, total = dist.sigmas, len(dist.sigmas)
        counts, edges = np.histogram(sigmas, bins=dist.bin_count(bins))
        share = 100 * counts / total
        top = float(share.max())
        fig.add_trace(go.Bar(
            x=(edges[:-1] + edges[1:]) / 2, y=share, width=np.diff(edges), marker_color="lightsteelblue", showlegend=False,
            hovertemplate="σmax %{x:.3f} м<br>%{y:.2f} % расстановок<extra></extra>",
        ), row=n, col=1)

        idx = np.unique(np.round(np.geomspace(1, total, 800)).astype(int)) - 1
        fig.add_trace(go.Scatter(
            x=sigmas[idx], y=100 * (idx + 1) / total, mode="lines", line=dict(color="lightsteelblue", width=3), showlegend=False,
            hovertemplate="σmax ≤ %{x:.3f} м: %{y:.3g} %<extra></extra>",
        ), row=n, col=2)

        statuses = [s for s in STATUSES if any(r.expert.status == s for r in evaluation.experts)]
        for lane, status in enumerate(statuses, start=1):
            members = [r for r in evaluation.experts if r.expert.status == status]
            style = dict(size=11, color=COLORS.get(status, "gray"), line=dict(width=1, color="black"))
            common = dict(mode="markers", marker=style, name=status, legendgroup=status, text=[_hover(r) for r in members],
                          hovertemplate="%{text}<extra></extra>", showlegend=status not in shown)
            fig.add_trace(go.Scatter(x=[r.sigma for r in members], y=[-lane * LANE * top] * len(members), **common), row=n, col=1)
            shown.add(status)
            percent = [max(100 * np.searchsorted(sigmas, r.sigma + 1e-12, side="right") / total, 100 / total) for r in members]
            fig.add_trace(go.Scatter(x=[r.sigma for r in members], y=percent, **{**common, "showlegend": False}), row=n, col=2)

        best = evaluation.best_optimizer
        reference, label = (best.sigma, f"оптимизатор: {best.label} {best.sigma:.3f} м") if best else (dist.optimum, f"оптимум выборки {dist.optimum:.3f} м")
        for col in (1, 2):
            fig.add_vline(x=reference, line=dict(color="seagreen", width=2, dash="dash"), row=n, col=col,
                          annotation_text=label if col == 1 else None, annotation_position="top right")
        fig.update_yaxes(range=[-(len(statuses) + 1) * LANE * top, top * 1.15], row=n, col=1)
        fig.update_yaxes(type="log", row=n, col=2)

    fig.update_xaxes(title_text="Наибольшая СКП положения, м")
    fig.update_yaxes(title_text="Доля расстановок, %")
    fig.update_layout(
        title="Решения экспертов на фоне распределения всех возможных расстановок", template="plotly_white",
        height=440 * len(rows), bargap=0.02, legend_title_text="Статус эксперта",
    )
    return fig
