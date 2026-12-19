from dataclasses import replace

import ezdxf
import pytest

from src.geometry import Distance, Point
from src.loaders import load_network, min_gyro_length_from_toml
from src.network import Network, Zone
from src.optimization import Tolerance, select_azimuth_sides, select_for_tolerance
from src.precision import azimuth_scheme, polyline_scheme


def observations(net):
    return polyline_scheme(net) + azimuth_scheme(net)


def limited(chain, minimum, azimuths=(), zones=()):
    net = replace(chain, azimuths=[], zones=list(zones), min_gyro_length=minimum)
    for i, j in azimuths:
        net.add_azimuth(i, j)
    return net


def test_side_length(chain):
    assert chain.side_length(0, 2) == pytest.approx(100.4988, abs=1e-4)
    assert chain.side_length(2, 3) == pytest.approx(101.9804, abs=1e-4)


def test_no_limit_changes_nothing(chain):
    assert chain.min_gyro_length == 0.0 and chain.placeable_edges() == chain.edges()


def test_short_sides_are_excluded(chain):
    net = limited(chain, 101.0)
    assert [net.is_too_short(*e) for e in net.edges()] == [True, True, False, False]
    assert net.placeable_edges() == [(2, 3), (3, 4)]


def test_equal_length_is_allowed(chain):
    net = limited(chain, chain.side_length(2, 3))
    assert (2, 3) in net.placeable_edges()


def test_measured_short_side_stays_in_network(chain):
    net = limited(chain, 101.0, [(0, 2)])
    assert (0, 2) in net.edges() and (0, 2) not in net.placeable_edges()
    assert net.unmeasured_edges() == [(1, 4), (2, 3), (3, 4)]


def test_limit_and_zones_combine(chain):
    zone = Zone.from_points([Point(-50, 150), Point(-50, 250), Point(50, 250), Point(50, 150)])
    net = limited(chain, 101.0, zones=[zone])
    assert net.placeable_edges() == []
    assert limited(chain, 0.0, zones=[zone]).placeable_edges() == [(0, 2), (1, 4)]


def test_selection_uses_only_long_enough_sides(chain, accuracy):
    net = limited(chain, 101.0)
    assert select_azimuth_sides(net, observations(net), accuracy, 2).sides == [(2, 3), (3, 4)]
    with pytest.raises(ValueError):
        select_azimuth_sides(net, observations(net), accuracy, 3)


def test_limit_never_improves_the_optimum(chain, accuracy):
    free = select_azimuth_sides(chain, observations(chain), accuracy, 2)
    net = limited(chain, 101.0)
    assert select_azimuth_sides(net, observations(net), accuracy, 2).max_sigma >= free.max_sigma - 1e-12


def test_existing_short_side_is_still_used(chain, accuracy):
    bare = limited(chain, 101.0)
    net = limited(chain, 101.0, [(0, 2)])
    before = select_azimuth_sides(bare, observations(bare), accuracy, 1)
    after = select_azimuth_sides(net, observations(net), accuracy, 1)
    assert after.baseline_max_sigma < before.baseline_max_sigma
    assert set(after.sides) <= {(2, 3), (3, 4)}


def test_no_candidates_is_handled(chain, accuracy):
    net = limited(chain, 1000.0)
    base = select_azimuth_sides(chain, observations(chain), accuracy, 1).baseline_max_sigma
    with pytest.raises(ValueError):
        select_azimuth_sides(net, observations(net), accuracy, 1)
    unreachable = select_for_tolerance(net, observations(net), accuracy, Tolerance(Distance(2 * base * 0.9), 2.0))
    assert unreachable.selection is None and unreachable.best_possible == pytest.approx(base)
    satisfied = select_for_tolerance(net, observations(net), accuracy, Tolerance(Distance(2 * base * 1.1), 2.0))
    assert satisfied.selection.sides == []


def test_min_gyro_length_from_toml(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("")
    assert min_gyro_length_from_toml(path) == 0.0
    path.write_text("[constraints]\nmin_gyro_side_m = 150\n")
    assert min_gyro_length_from_toml(path) == 150.0
    path.write_text("[constraints]\nmin_gyro_side_m = -1\n")
    with pytest.raises(ValueError):
        min_gyro_length_from_toml(path)


def test_load_network_sets_limit(tmp_path):
    path = tmp_path / "network.dxf"
    doc = ezdxf.new()
    doc.modelspace().add_lwpolyline([(0, 0), (0, 100), (0, 200)], format="xy")
    doc.modelspace().add_circle((0, 0), 1)
    doc.saveas(path)
    assert load_network(path).min_gyro_length == 0.0
    net = load_network(path, min_gyro_length=150.0)
    assert net.min_gyro_length == 150.0 and net.placeable_edges() == []
