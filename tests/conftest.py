import matplotlib
import pytest

matplotlib.use("Agg")

from src.geometry import Angle, Distance, Point
from src.network import Network
from src.precision import Accuracy


@pytest.fixture
def accuracy():
    return Accuracy(Distance(0.01), Angle.from_arcsec(20), Angle.from_arcsec(30))


@pytest.fixture
def corner():
    """Определяемый пункт 0 в начале координат, исходные — в 100 м по осям."""
    return Network([Point(0, 0), Point(100, 0), Point(0, 100)], {1, 2}, [])


@pytest.fixture
def cross(corner):
    """Сеть corner с ходом 1–0–2: две стороны, 0–1 и 0–2."""
    return Network(corner.points, corner.known, [[1, 0, 2]])


@pytest.fixture
def star():
    """Узел 0 с тремя соседями; два хода проходят через него."""
    pts = [Point(0, 0), Point(10, 0), Point(0, 10), Point(-10, 0)]
    return Network(pts, {1}, [[1, 0, 2], [3, 0, 1]])


@pytest.fixture
def chain():
    """Ход между двумя исходными пунктами: K1 – P1 – P2 – P3 – K2; кандидатов на азимут четыре."""
    pts = [Point(0, 0), Point(0, 400), Point(10, 100), Point(-10, 200), Point(10, 300)]
    return Network(pts, {0, 1}, [[0, 2, 3, 4, 1]])
