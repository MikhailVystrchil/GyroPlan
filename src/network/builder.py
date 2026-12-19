from loguru import logger

from src.geometry import Point

from .model import Network


def build_network(polylines: list[list[Point]], circles: list[Point], tol: float = 1e-3) -> Network:
    """Склеивает совпадающие вершины в пункты. Центры кругов — исходные пункты."""
    index: dict[tuple[int, int], int] = {}
    points: list[Point] = []

    def point_id(p: Point) -> int:
        key = (round(p.x / tol), round(p.y / tol))
        if key not in index:
            index[key] = len(points)
            points.append(p)
        return index[key]

    known = {point_id(c) for c in circles}
    traverses = [[point_id(p) for p in line] for line in polylines]
    logger.debug("Склейка вершин: допуск {}", tol)
    return Network(points, known, traverses)
