import csv

import numpy as np
import pytest

from src.export import export_covariance, export_points, export_results, export_sides
from src.precision import azimuth_scheme, predict_precision
from src.precision.observations import AngleObs, DistanceObs
from src.visualization import plot_covariance_mpl, plot_covariance_plotly

OBSERVATIONS = [DistanceObs(0, 1), DistanceObs(0, 2), AngleObs(0, 1, 2)]


@pytest.fixture
def prec(cross, accuracy):
    cross.add_azimuth(0, 1)
    return predict_precision(cross, OBSERVATIONS + azimuth_scheme(cross), accuracy)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_labels_and_correlation(prec):
    assert prec.labels == ["x0", "y0"]
    assert np.diag(prec.correlation) == pytest.approx(1)
    assert np.abs(prec.correlation).max() <= 1 + 1e-12


@pytest.mark.parametrize("normalize", [True, False])
def test_covariance_plots_show_whole_matrix(prec, normalize):
    mpl_image = plot_covariance_mpl(prec, normalize).axes[0].images[0]
    plotly_z = plot_covariance_plotly(prec, normalize).data[0].z
    assert mpl_image.get_array().shape == plotly_z.shape == prec.cov.shape


def test_export_points(cross, prec, tmp_path):
    export_points(cross, prec, tmp_path / "points.csv")
    header, row = read(tmp_path / "points.csv")
    assert header[0] == "point_id" and row[0] == "0"
    assert float(row[5]) == pytest.approx(prec.sigma_p[0])
    assert float(row[6]) == pytest.approx(prec.ellipses[0].a.m)


def test_export_sides(cross, prec, tmp_path):
    export_sides(cross, prec, tmp_path / "sides.csv")
    header, *rows = read(tmp_path / "sides.csv")
    assert len(rows) == 2
    assert dict(zip(header, rows[0]))["azimuth_measured"] == "True"
    assert dict(zip(header, rows[1]))["relative"] == prec.sides[1].relative


def test_export_covariance_round_trip(prec, tmp_path):
    export_covariance(prec, tmp_path / "cov.csv")
    header, *rows = read(tmp_path / "cov.csv")
    assert header == ["", "x0", "y0"]
    assert np.array([[float(v) for v in r[1:]] for r in rows]) == pytest.approx(prec.cov)


def test_export_results_writes_three_files(cross, prec, tmp_path):
    export_results(cross, prec, tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["covariance.csv", "points.csv", "sides.csv"]
