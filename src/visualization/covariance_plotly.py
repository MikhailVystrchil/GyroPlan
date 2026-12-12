import numpy as np
import plotly.graph_objects as go

from src.precision import Precision

from .common import covariance_matrix

MAX_TICKS = 30


def plot_covariance_plotly(precision: Precision, normalize: bool = True) -> go.Figure:
    """Интерактивная матрица корреляций (или ковариаций); подсказка показывает пару параметров и значение."""
    z, label = covariance_matrix(precision, normalize)
    lim = np.abs(z).max()
    labels = precision.labels
    ticks = labels[:: max(2, len(labels) // MAX_TICKS)]

    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, zmin=-lim, zmax=lim, colorscale="RdBu", reversescale=True,
        colorbar=dict(title=label), hovertemplate="%{y} × %{x}<br>%{z:.3e}<extra></extra>",
    ))
    fig.update_layout(
        title=f"{label}: координаты определяемых пунктов",
        xaxis=dict(type="category", tickvals=ticks, tickangle=90, tickfont_size=8),
        yaxis=dict(type="category", tickvals=ticks, tickfont_size=8, autorange="reversed", scaleanchor="x"),
        template="plotly_white", height=850, width=900,
    )
    return fig
