from pathlib import Path

import numpy as np
import pytest

from src.loaders import load_network
from src.precision import Accuracy, pole_scheme, polyline_scheme, predict_precision
from src.precision.observations import AngleObs, DistanceObs

DXF = Path(__file__).parent.parent / "data" / "network.dxf"


def test_accuracy_from_toml(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[accuracy]\ndistance_m = 0.02\nangle_arcsec = 10\n")
    accuracy = Accuracy.from_toml(path)
    assert accuracy.distance.m == pytest.approx(0.02)
    assert accuracy.angle.arcsec == pytest.approx(10)


def test_orthogonal_distances_give_sigma_of_distance(corner, accuracy):
    prec = predict_precision(corner, [DistanceObs(0, 1), DistanceObs(0, 2)], accuracy)
    assert prec.sigma_x == pytest.approx([0.01])
    assert prec.sigma_y == pytest.approx([0.01])


def test_angle_matches_closed_form(corner, accuracy):
    prec = predict_precision(corner, [DistanceObs(0, 1), DistanceObs(0, 2), AngleObs(0, 1, 2)], accuracy)
    w = 1 / 0.01**2
    k = (1 / (100 * accuracy.angle.rad)) ** 2
    expected = np.sqrt(0.5 * (1 / w + 1 / (w + 2 * k)))
    assert prec.sigma_x[0] == pytest.approx(expected, rel=1e-6)


def test_ellipse_axes_match_eigenvalues(corner, accuracy):
    prec = predict_precision(corner, [DistanceObs(0, 1), DistanceObs(0, 2), AngleObs(0, 1, 2)], accuracy)
    a, b, _ = prec.ellipses()
    eigenvalues = np.linalg.eigvalsh(prec.cov)
    assert [b[0], a[0]] == pytest.approx(np.sqrt(eigenvalues))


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