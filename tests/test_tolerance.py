from pathlib import Path

import pytest

from src.geometry import Distance
from src.loaders import load_network
from src.optimization import Tolerance, analyze_search, select_azimuth_sides, select_for_tolerance
from src.precision import polyline_scheme
from src.visualization import plot_search_mpl, plot_search_plotly

DXF = Path(__file__).parent.parent / "data" / "network.dxf"


def tolerance(sigma: float) -> Tolerance:
    return Tolerance(Distance(2 * sigma), 2.0)


def sigmas(chain, accuracy, counts=(1, 2, 3)):
    return [select_azimuth_sides(chain, polyline_scheme(chain), accuracy, k).max_sigma for k in counts]


def test_tolerance_from_toml(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[tolerance]\nlimit_m = 0.3\nfactor = 2\n")
    assert Tolerance.from_toml(path).sigma.m == pytest.approx(0.15)


def test_minimal_number_of_sides(chain, accuracy):
    s1, s2, s3 = sigmas(chain, accuracy)
    for target, count in [(s1 * 1.0001, 1), ((s1 + s2) / 2, 2), (s2 * 1.0001, 2), ((s2 + s3) / 2, 3)]:
        result = select_for_tolerance(chain, polyline_scheme(chain), accuracy, tolerance(target))
        assert len(result.selection.sides) == count
        assert result.selection.max_sigma <= target
        assert result.curve[-1] == result.selection.max_sigma


def test_tolerance_already_met_needs_no_sides(chain, accuracy):
    base = select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 1).baseline_max_sigma
    result = select_for_tolerance(chain, polyline_scheme(chain), accuracy, tolerance(base * 1.1))
    assert result.selection.sides == []


def test_unreachable_tolerance(chain, accuracy):
    result = select_for_tolerance(chain, polyline_scheme(chain), accuracy, tolerance(1e-6))
    assert result.selection is None and result.best_possible > 1e-6


def test_tolerance_line_on_plots(chain, accuracy):
    report = analyze_search(chain, polyline_scheme(chain), accuracy, 2, samples=20, tolerance=0.01)
    assert plot_search_plotly(chain, report).layout.shapes
    assert any(line.get_ydata()[0] == 0.01 for line in plot_search_mpl(chain, report).axes[1].lines)


@pytest.mark.parametrize("sigma, sides", [
    (0.15, [(43, 44), (77, 78)]),
    (0.12, [(39, 40), (44, 45), (77, 78)]),
])
def test_real_network(accuracy, sigma, sides):
    net = load_network(DXF)
    result = select_for_tolerance(net, polyline_scheme(net), accuracy, tolerance(sigma))
    assert result.selection.sides == sides and result.selection.max_sigma <= sigma
