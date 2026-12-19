import pytest

from src.network import Network
from src.precision import azimuth_scheme, predict_precision
from src.precision.observations import AngleObs, DistanceObs
from src.visualization import plot_network_mpl, plot_network_plotly

OBSERVATIONS = [DistanceObs(0, 1), DistanceObs(0, 2), AngleObs(0, 1, 2)]
AZIMUTH_LABEL = "Стороны с дир. углом"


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


@pytest.mark.parametrize("plot, title, legend", BACKENDS)
def test_plot_marks_sides_with_azimuth(plot, title, legend, cross, accuracy):
    prec = predict_precision(cross, OBSERVATIONS, accuracy)
    assert AZIMUTH_LABEL not in legend(plot(cross, prec))
    cross.add_azimuth(0, 1)
    prec = predict_precision(cross, OBSERVATIONS + azimuth_scheme(cross), accuracy)
    assert AZIMUTH_LABEL in legend(plot(cross, prec))


def test_plotly_side_hover_shows_errors(cross, accuracy):
    cross.add_azimuth(0, 1)
    prec = predict_precision(cross, OBSERVATIONS + azimuth_scheme(cross), accuracy)
    trace = next(t for t in plot_network_plotly(cross, prec).data if t.name == "Погрешности сторон")
    assert len(trace.hovertext) == 10
    assert "1:" in trace.hovertext[0] and "дир. угол измерен" in trace.hovertext[0]


def adjusted(cross, accuracy):
    cross.add_azimuth(0, 1)
    return predict_precision(cross, OBSERVATIONS + azimuth_scheme(cross), accuracy)


def test_mpl_labels_adjusted_azimuth_sigma(cross, accuracy):
    prec = adjusted(cross, accuracy)
    texts = [t.get_text() for t in plot_network_mpl(cross, prec).axes[0].texts]
    assert texts == [f"σα = {prec.sides[0].sigma_azimuth.arcsec:.1f}″"]


def test_plotly_labels_adjusted_azimuth_sigma(cross, accuracy):
    prec = adjusted(cross, accuracy)
    trace = next(t for t in plot_network_plotly(cross, prec).data if t.name == "Подписи дир. углов")
    assert list(trace.text) == [f"σα = {prec.sides[0].sigma_azimuth.arcsec:.1f}″"]
    assert prec.sides[0].sigma_azimuth.arcsec < accuracy.azimuth.arcsec
