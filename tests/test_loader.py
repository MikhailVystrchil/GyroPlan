import ezdxf
import pytest

from src.geometry import Point
from src.loaders import load_network


@pytest.fixture
def dxf_path(tmp_path):
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (10, 0), (10, 10), (20, 10)])
    msp.add_lwpolyline([(10, 10), (10, 20), (0, 20)])
    msp.add_lwpolyline([(0, 0), (5, 5)])
    msp.add_circle((0, 0), 0.5)
    path = tmp_path / "net.dxf"
    doc.saveas(path)
    return path


def test_short_polylines_are_dropped(dxf_path):
    assert len(load_network(dxf_path).traverses) == 2


def test_shared_vertices_are_merged(dxf_path):
    net = load_network(dxf_path)
    assert len(net.points) == 6
    assert net.traverses[0][2] == net.traverses[1][0]


def test_circle_marks_known_point(dxf_path):
    net = load_network(dxf_path)
    assert [net.points[i] for i in net.known] == [Point(0, 0)]
