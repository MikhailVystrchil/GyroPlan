from src.geometry import Point
from src.network import Network
from src.precision import predict_precision
from src.precision.observations import AngleObs, DistanceObs
from src.visualization import plot_network


def test_plot_network_draws_unique_edges():
    net = Network(
        points=[Point(0, 0), Point(10, 0), Point(10, 10)],
        known={0},
        traverses=[[0, 1, 2], [2, 1, 0]],
    )
    ax = plot_network(net).axes[0]
    assert "2 сторон" in ax.get_title()


def test_plot_network_draws_error_ellipses(corner, accuracy):
    prec = predict_precision(corner, [DistanceObs(0, 1), DistanceObs(0, 2), AngleObs(0, 1, 2)], accuracy)
    ax = plot_network(corner, prec).axes[0]
    labels = ax.get_legend_handles_labels()[1]
    assert any("Эллипсы" in label for label in labels)
