from dataclasses import replace

import ezdxf
import matplotlib.pyplot as plt
import pytest

from src.geometry import Point
from src.loaders import load_network, read_zones
from src.network import Network, Zone
from src.network.zones import segments_intersect
from src.optimization import analyze_search, select_azimuth_sides, select_for_tolerance, Tolerance
from src.geometry import Distance
from src.precision import azimuth_scheme, polyline_scheme, predict_precision
from src.visualization import plot_network_mpl, plot_network_plotly, plot_search_mpl, plot_search_plotly
from src.visualization.zones import ZONE_LABEL, draw_zones, zone_handle, zone_outlines, zone_trace

SQUARE = Zone.from_points([Point(0, 0), Point(0, 10), Point(10, 10), Point(10, 0), Point(0, 0)])
ZONE_ON_MIDDLE = Zone.from_points([Point(-50, 150), Point(-50, 250), Point(50, 250), Point(50, 150)])


def observations(net):
    return polyline_scheme(net) + azimuth_scheme(net)


def zoned(chain, azimuths=()):
    net = replace(chain, azimuths=[], zones=[ZONE_ON_MIDDLE])
    for i, j in azimuths:
        net.add_azimuth(i, j)
    return net


def test_zone_drops_closing_vertex_and_needs_three_vertices():
    assert len(SQUARE.vertices) == 4
    with pytest.raises(ValueError):
        Zone(((0.0, 0.0), (1.0, 1.0)))


@pytest.mark.parametrize("point, expected", [((5, 5), True), ((0, 0), True), ((10, 5), True), ((11, 5), False), ((-0.001, 5), False)])
def test_contains(point, expected):
    assert SQUARE.contains(point) is expected


@pytest.mark.parametrize("a, b, expected", [
    ((2, 2), (8, 8), True),
    ((-5, 5), (5, 5), True),
    ((-5, 5), (15, 5), True),
    ((-5, -5), (15, 15), True),
    ((-5, 0), (0, -5), False),
    ((10, 10), (20, 20), True),
    ((-5, 10), (15, 10), True),
    ((11, 0), (11, 10), False),
    ((-1, -1), (-1, 20), False),
    ((0, 12), (10, 12), False),
])
def test_zone_touches_segment(a, b, expected):
    assert SQUARE.touches_segment(a, b) is expected


def test_segment_intersection_cases():
    assert segments_intersect((0, 0), (2, 2), (0, 2), (2, 0))
    assert segments_intersect((0, 0), (4, 0), (2, 0), (6, 0))
    assert not segments_intersect((0, 0), (1, 0), (2, 0), (3, 0))
    assert segments_intersect((1, 1), (1, 1), (0, 0), (2, 2))
    assert not segments_intersect((1, 2), (1, 2), (0, 0), (2, 2))


def test_network_forbids_sides_in_or_crossing_zone(chain):
    net = zoned(chain)
    assert net.edges() == [(0, 2), (1, 4), (2, 3), (3, 4)]
    assert net.placeable_edges() == [(0, 2), (1, 4)]
    assert [net.is_forbidden(*e) for e in net.edges()] == [False, False, True, True]


def test_measured_sides_are_not_placeable_but_stay_in_network(chain):
    net = zoned(chain, [(2, 3)])
    assert (2, 3) not in net.placeable_edges() and (2, 3) in net.edges()
    assert net.unmeasured_edges() == [(0, 2), (1, 4), (3, 4)]


def test_side_crossing_zone_without_vertices_inside_is_forbidden():
    pts = [Point(0, 0), Point(0, 100), Point(0, 200)]
    zone = Zone.from_points([Point(-5, 90), Point(-5, 110), Point(5, 110), Point(5, 90)])
    net = Network(pts, {0, 2}, [[0, 2]], zones=[zone])
    assert net.is_forbidden(0, 2) and net.placeable_edges() == []


def test_selection_never_uses_forbidden_sides(chain, accuracy):
    net = zoned(chain)
    selection = select_azimuth_sides(net, observations(net), accuracy, 2)
    assert selection.sides == [(0, 2), (1, 4)]
    with pytest.raises(ValueError):
        select_azimuth_sides(net, observations(net), accuracy, 3)


def test_zones_never_improve_the_optimum(chain, accuracy):
    free = select_azimuth_sides(chain, observations(chain), accuracy, 2)
    net = zoned(chain)
    restricted = select_azimuth_sides(net, observations(net), accuracy, 2)
    assert restricted.max_sigma >= free.max_sigma - 1e-12


def test_existing_azimuth_inside_zone_is_still_used(chain, accuracy):
    bare = zoned(chain)
    net = zoned(chain, [(2, 3)])
    before = select_azimuth_sides(bare, observations(bare), accuracy, 1)
    after = select_azimuth_sides(net, observations(net), accuracy, 1)
    assert after.baseline_max_sigma < before.baseline_max_sigma
    assert not set(after.sides) & {(2, 3), (3, 4)}


def test_tolerance_unreachable_when_it_needs_forbidden_sides(chain, accuracy):
    net = zoned(chain)
    all_four = select_azimuth_sides(chain, observations(chain), accuracy, 4).max_sigma
    allowed = select_azimuth_sides(net, observations(net), accuracy, 2).max_sigma
    target = (all_four + allowed) / 2
    tolerance = Tolerance(Distance(2 * target), 2.0)
    assert select_for_tolerance(chain, observations(chain), accuracy, tolerance).selection is not None
    result = select_for_tolerance(net, observations(net), accuracy, tolerance)
    assert result.selection is None and result.best_possible == pytest.approx(allowed)


def write_dxf(path, closed=(), opened=(), circles=()):
    doc = ezdxf.new()
    msp = doc.modelspace()
    for pts in closed:
        msp.add_lwpolyline(pts, format="xy", close=True)
    for pts in opened:
        msp.add_lwpolyline(pts, format="xy")
    for center in circles:
        msp.add_circle(center, 1)
    doc.saveas(path)


def test_read_zones_takes_only_closed_polylines(tmp_path):
    path = tmp_path / "zones.dxf"
    write_dxf(path, closed=[[(100, 200), (110, 200), (110, 210)]], opened=[[(0, 0), (5, 0), (5, 5)], [(0, 0), (1, 1), (2, 0), (0, 0)]])
    zones = read_zones(path)
    assert len(zones) == 2 and zones[0].vertices[0] == (200.0, 100.0)


def test_read_zones_requires_closed_polylines(tmp_path):
    path = tmp_path / "zones.dxf"
    write_dxf(path, opened=[[(0, 0), (5, 0), (5, 5)]])
    with pytest.raises(ValueError):
        read_zones(path)


def test_load_network_with_and_without_zones(tmp_path):
    network, zones = tmp_path / "network.dxf", tmp_path / "zones.dxf"
    write_dxf(network, opened=[[(0, 0), (0, 100), (0, 200)]], circles=[(0, 0)])
    write_dxf(zones, closed=[[(-5, 90), (5, 90), (5, 110), (-5, 110)]])
    assert load_network(network).zones == []
    net = load_network(network, zones)
    assert len(net.zones) == 1 and net.placeable_edges() == []


def test_zones_are_drawn_on_all_plots(chain, accuracy):
    net = zoned(chain)
    precision = predict_precision(net, polyline_scheme(net), accuracy)
    assert ZONE_LABEL in [t.name for t in plot_network_plotly(net, precision).data]
    ax = plot_network_mpl(net, precision).axes[0]
    assert any(p.get_label() == ZONE_LABEL for p in ax.patches)

    report = analyze_search(net, observations(net), accuracy, 1, samples=20)
    assert ZONE_LABEL in [t.name for t in plot_search_plotly(net, report).data]
    assert any(p.get_label() == ZONE_LABEL for p in plot_search_mpl(net, report).axes[2].patches)


def test_zone_drawing_helpers(chain):
    net = zoned(chain)
    ring = zone_outlines(net)[0]
    assert ring.shape == (5, 2) and tuple(ring[0]) == tuple(ring[-1]) == (150, -50)
    assert zone_trace(net).fill == "toself" and zone_trace(net).x[-1] is None
    fig, ax = plt.subplots()
    draw_zones(ax, net)
    assert len(ax.patches) == 1 and zone_handle().get_label() == ZONE_LABEL
    plt.close(fig)
