import matplotlib
import pytest

matplotlib.use("Agg")

from src.network import Network
from src.geometry import Angle, Distance, Point
from src.precision import Accuracy


@pytest.fixture
def accuracy():
    return Accuracy(Distance(0.01), Angle.from_arcsec(20))

@pytest.fixture
def corner():
    """Определяемый пункт 0 в начале координат, исходные — в 100 м по осям."""
    return Network([Point(0, 0), Point(100, 0), Point(0, 100)], {1, 2}, [])


@pytest.fixture
def star():
    """Узел 0 с тремя соседями; два хода проходят через него."""
    pts = [Point(0, 0), Point(10, 0), Point(0, 10), Point(-10, 0)]
    return Network(pts, {1}, [[1, 0, 2], [3, 0, 1]])
