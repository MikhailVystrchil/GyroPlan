import pytest

from src.network import Network
from src.precision import predict_precision
from src.precision.observations import AngleObs, DistanceObs
from src.visualization import plot_network_mpl, plot_network_plotly

OBSERVATIONS = [DistanceObs(0, 1), DistanceObs(0, 2), AngleObs(0, 1, 2)]


def title_mpl(fig):
    return fig.axes[0].get_title()


def title_plotly(fig):
    return fig.layout.title.text


def legend_mpl(fig):
    return fig.axes[0].get_legend_handles_labels()[1]


def legend_plotly(fig):
    return [trace.name for trace in fig.data]


BACKENDS = [(plot_network_mpl, title_mpl, legend_mpl), (plot_network_plotly, title_plotly, legend_plotly)]


@pytest.mark.parametrize("plot, title, legend", BACKENDS)
def test_plot_draws_unique_edges(plot, title, legend, corner, accuracy):
    net = Network(corner.points, corner.known, [[1, 0, 2], [2, 0, 1]])
    prec = predict_precision(net, OBSERVATIONS, accuracy)
    assert "2 сторон" in title(plot(net, prec))


@pytest.mark.parametrize("plot, title, legend", BACKENDS)
def test_plot_draws_error_ellipses(plot, title, legend, corner, accuracy):
    prec = predict_precision(corner, OBSERVATIONS, accuracy)
    assert any("Эллипсы" in name for name in legend(plot(corner, prec)))