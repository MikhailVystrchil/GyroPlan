from pathlib import Path

import ezdxf
from loguru import logger

from src.geometry import Point


def _point(x: float, y: float) -> Point:
    # В CAD X — восток, Y — север; в геодезии наоборот.
    return Point(x=y, y=x)


def read_dxf(path: str | Path) -> tuple[list[list[Point]], list[Point]]:
    msp = ezdxf.readfile(path).modelspace()
    polylines = [[_point(x, y) for x, y in e.get_points("xy")] for e in msp.query("LWPOLYLINE")]
    circles = [_point(e.dxf.center.x, e.dxf.center.y) for e in msp.query("CIRCLE")]
    logger.info("Прочитано {}: {} полилиний, {} кругов", path, len(polylines), len(circles))
    return polylines, circles
