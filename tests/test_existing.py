from dataclasses import replace

import pytest

from src.geometry import Distance
from src.network import add_azimuths_from_toml
from src.optimization import (
    Tolerance, analyze_search, compare_with_ideal, select_azimuth_sides, select_for_tolerance,
)
from src.precision import azimuth_scheme, polyline_scheme
from src.visualization import plot_search_mpl, plot_search_plotly


def with_existing(chain, sides):
    net = replace(chain, azimuths=[])
    for i, j in sides:
        net.add_azimuth(i, j)
    return net


def observations(net):
    return polyline_scheme(net) + azimuth_scheme(net)


def test_add_azimuths_from_toml(chain, tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[azimuths]\nsides = [[3, 2], [0, 2]]\n")
    net = replace(chain, azimuths=[])
    assert add_azimuths_from_toml(net, path) == [(3, 2), (0, 2)]
    assert net.azimuths == [(3, 2), (0, 2)]


@pytest.mark.parametrize("sides", ["[[0, 4]]", "[[0, 2], [2, 0]]"])
def test_add_azimuths_rejects_bad_sides(chain, tmp_path, sides):
    path = tmp_path / "config.toml"
    path.write_text(f"[azimuths]\nsides = {sides}\n")
    with pytest.raises(ValueError):
        add_azimuths_from_toml(replace(chain, azimuths=[]), path)


def test_selection_accounts_for_existing_sides(chain, accuracy):
    bare = with_existing(chain, [])
    net = with_existing(chain, [(2, 3)])
    fresh = select_azimuth_sides(bare, observations(bare), accuracy, 1)
    selection = select_azimuth_sides(net, observations(net), accuracy, 1)
    assert (2, 3) not in selection.sides
    assert selection.baseline_max_sigma < fresh.baseline_max_sigma
    comparison = compare_with_ideal(net, accuracy, selection.sides)
    assert comparison.sigma_total == pytest.approx(selection.max_sigma)
    assert comparison.sigma_existing == pytest.approx(selection.baseline_max_sigma)
    assert comparison.sigma_existing >= comparison.sigma_existing_ideal - 1e-12
    assert comparison.sigma_total >= comparison.sigma_total_ideal - 1e-12


def test_tolerance_needs_no_more_sides_with_existing(chain, accuracy):
    bare = with_existing(chain, [])
    net = with_existing(chain, [(2, 3)])
    target = select_azimuth_sides(bare, observations(bare), accuracy, 2).max_sigma * 1.0001
    tolerance = Tolerance(Distance(2 * target), 2.0)
    fresh = select_for_tolerance(bare, observations(bare), accuracy, tolerance)
    result = select_for_tolerance(net, observations(net), accuracy, tolerance)
    assert len(result.selection.sides) <= len(fresh.selection.sides)
    assert (2, 3) not in result.selection.sides


def test_existing_sides_on_plots(chain, accuracy):
    net = with_existing(chain, [(2, 3)])
    report = analyze_search(net, observations(net), accuracy, 1, samples=20)
    assert report.existing == [(2, 3)] and "учтено 1 имеющихся" in report.summary()
    names = [t.name for t in plot_search_plotly(net, report).data]
    assert "Ранее определённые стороны" in names
    assert len(plot_search_mpl(net, report).axes) >= 3
