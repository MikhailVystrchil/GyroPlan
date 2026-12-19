import math
from pathlib import Path

import numpy as np
import pytest

from src.geometry import Point
from src.loaders import load_network
from src.network import Network
from src.precision import Accuracy, azimuth_scheme, pole_scheme, polyline_scheme, predict_precision
from src.precision.observations import AngleObs, AzimuthObs, DistanceObs

DXF = Path(__file__).parent.parent / "data" / "network.dxf"
OBSERVATIONS = [DistanceObs(0, 1), DistanceObs(0, 2), AngleObs(0, 1, 2)]


def test_accuracy_from_toml(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[accuracy]\ndistance_m = 0.02\nangle_arcsec = 10\nazimuth_arcsec = 30\n")
    accuracy = Accuracy.from_toml(path)
    assert accuracy.distance.m == pytest.approx(0.02)
    assert accuracy.angle.arcsec == pytest.approx(10)
    assert accuracy.azimuth.arcsec == pytest.approx(30)


def test_orthogonal_distances_give_sigma_of_distance(corner, accuracy):
    prec = predict_precision(corner, [DistanceObs(0, 1), DistanceObs(0, 2)], accuracy)
    assert prec.sigma_x == pytest.approx([0.01])
    assert prec.sigma_y == pytest.approx([0.01])


def test_angle_matches_closed_form(corner, accuracy):
    prec = predict_precision(corner, OBSERVATIONS, accuracy)
    w = 1 / 0.01**2
    k = (1 / (100 * accuracy.angle.rad)) ** 2
    expected = np.sqrt(0.5 * (1 / w + 1 / (w + 2 * k)))
    assert prec.sigma_x[0] == pytest.approx(expected, rel=1e-6)


def test_azimuth_gives_cross_sigma_of_side_length_times_sigma(accuracy):
    net = Network([Point(0, 0), Point(100, 0)], {1}, [])
    net.add_azimuth(0, 1)
    prec = predict_precision(net, [DistanceObs(0, 1)] + azimuth_scheme(net), accuracy)
    assert prec.sigma_x == pytest.approx([0.01])
    assert prec.sigma_y == pytest.approx([100 * accuracy.azimuth.rad])


def test_azimuth_does_not_worsen_precision(corner, accuracy):
    before = predict_precision(corner, OBSERVATIONS, accuracy)
    corner.add_azimuth(0, 1)
    after = predict_precision(corner, OBSERVATIONS + azimuth_scheme(corner), accuracy)
    assert after.sigma_p[0] < before.sigma_p[0]


def test_azimuth_scheme_follows_network(corner):
    corner.add_azimuth(1, 2)
    assert azimuth_scheme(corner) == [AzimuthObs(1, 2)]


def test_ellipses_are_stored_in_precision(corner, accuracy):
    prec = predict_precision(corner, OBSERVATIONS, accuracy)
    ellipse = prec.ellipses[0]
    assert (len(prec.ellipses), ellipse.point_id) == (1, 0)
    assert [ellipse.b.m, ellipse.a.m] == pytest.approx(np.sqrt(np.linalg.eigvalsh(prec.cov)))


def test_side_errors_are_stored_in_precision(cross, accuracy):
    prec = predict_precision(cross, [DistanceObs(0, 1), DistanceObs(0, 2)], accuracy)
    side = prec.sides[0]
    assert (side.i, side.j) == (0, 1)
    assert side.sigma_length.m == pytest.approx(0.01)
    assert side.relative == "1:10000"
    assert side.sigma_azimuth.rad == pytest.approx(1e-4)
    assert not side.azimuth_measured


def test_side_between_known_points_has_infinite_denominator(corner, accuracy):
    net = Network(corner.points, corner.known, [[1, 2]])
    prec = predict_precision(net, [DistanceObs(0, 1), DistanceObs(0, 2)], accuracy)
    assert math.isinf(prec.sides[0].relative_denominator)


def test_measured_sides_are_flagged(cross, accuracy):
    cross.add_azimuth(1, 0)
    prec = predict_precision(cross, OBSERVATIONS + azimuth_scheme(cross), accuracy)
    assert [s.azimuth_measured for s in prec.sides] == [True, False]


def test_scheme_observation_counts(star):
    assert len(polyline_scheme(star)) == 6
    assert len(pole_scheme(star)) == 5
    angles = [o for o in pole_scheme(star) if isinstance(o, AngleObs)]
    assert angles == [AngleObs(0, 1, 2), AngleObs(0, 1, 3)]


@pytest.mark.parametrize("scheme, max_sigma", [(polyline_scheme, 0.314), (pole_scheme, 0.325)])
def test_real_network(scheme, max_sigma, accuracy):
    net = load_network(DXF)
    prec = predict_precision(net, scheme(net), accuracy)
    assert prec.sigma_p.max() == pytest.approx(max_sigma, abs=1e-3)
