from math import dist
from pathlib import Path

import ezdxf
from loguru import logger

from src.network import Zone

from .dxf_reader import _point

CLOSE_TOL = 1e-6  # м: полилиния с совпадающими концами считается замкнутой


def read_zones(path: str | Path) -> list[Zone]:
    """Зоны обрушений: замкнутые LWPOLYLINE из DXF (флаг «замкнута» или совпадающие первая и последняя вершины)."""
    zones: list[Zone] = []
    skipped = 0
    for e in ezdxf.readfile(path).modelspace().query("LWPOLYLINE"):
        rows = e.get_points("xyb")
        points = [_point(x, y) for x, y, _ in rows]
        if len(points) < 3:
            skipped += 1
            continue
        closed = e.closed or dist((points[0].x, points[0].y), (points[-1].x, points[-1].y)) <= CLOSE_TOL
        if not closed or len({(round(p.x, 6), round(p.y, 6)) for p in points}) < 3:
            skipped += 1
            continue
        if any(abs(bulge) > 1e-12 for _, _, bulge in rows):
            logger.warning("В зоне есть дуги (bulge): они заменены хордами")
        zones.append(Zone.from_points(points))
    if not zones:
        raise ValueError(f"В {path} нет замкнутых полилиний: зоны обрушений не заданы")
    logger.info("Прочитано {}: {} зон обрушений, пропущено незамкнутых {}", path, len(zones), skipped)
    return zones
