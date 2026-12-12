from math import pi

import pytest

from src.geometry import Angle, Azimuth, Direction, Point

O = Point(0, 0)


@pytest.mark.parametrize("end, deg", [
    (Point(1, 0), 0), (Point(0, 1), 90), (Point(-1, 0), 180), (Point(0, -1), 270),
])
def test_azimuth_quadrants(end, deg):
    assert Direction(O, end).azimuth.deg == pytest.approx(deg)


def test_distance():
    assert Direction(O, Point(3, 4)).distance.m == pytest.approx(5)


def test_reverse_azimuth_differs_by_180():
    d = Direction(O, Point(1, 1))
    assert d.reverse().azimuth.deg == pytest.approx(d.azimuth.reverse().deg)
    assert d.azimuth.reverse().deg == pytest.approx(225)


def test_azimuth_is_normalized():
    assert Azimuth(-pi / 2).deg == pytest.approx(270)
    assert Azimuth.from_deg(370).deg == pytest.approx(10)


def test_azimuth_plus_angle_and_difference():
    a = Azimuth.from_deg(350) + Angle.from_deg(20)
    assert isinstance(a, Azimuth) and a.deg == pytest.approx(10)
    assert (Azimuth.from_deg(10) - Azimuth.from_deg(350)).deg == pytest.approx(20)
