import matplotlib

matplotlib.use("Agg")

from src.geometry import Point
from src.network import Network
from src.visualization import plot_network


def test_plot_network_draws_unique_edges():
    net = Network(
        points=[Point(0, 0), Point(10, 0), Point(10, 10)],
        known={0},
        traverses=[[0, 1, 2], [2, 1, 0]],
    )
    ax = plot_network(net).axes[0]
    assert "2 сторон" in ax.get_title()
