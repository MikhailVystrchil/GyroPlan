from dataclasses import dataclass
from math import dist, hypot

from src.geometry import Point

EPS = 1e-9  # м: расстояние, в пределах которого точка считается лежащей на линии

XY = tuple[float, float]


def _side(o: XY, a: XY, p: XY) -> int:
    """Сторона точки p относительно прямой o→a: 1 — слева, −1 — справа, 0 — на прямой (в пределах EPS)."""
    d = ((a[0] - o[0]) * (p[1] - o[1]) - (a[1] - o[1]) * (p[0] - o[0])) / hypot(a[0] - o[0], a[1] - o[1])
    return 0 if abs(d) <= EPS else (1 if d > 0 else -1)


def _within(a: XY, b: XY, p: XY) -> bool:
    """Точка p, лежащая на прямой ab, попадает в габарит отрезка."""
    return all(min(a[i], b[i]) - EPS <= p[i] <= max(a[i], b[i]) + EPS for i in (0, 1))


def point_on_segment(p: XY, a: XY, b: XY) -> bool:
    if dist(a, b) <= EPS:
        return dist(p, a) <= EPS
    return _side(a, b, p) == 0 and _within(a, b, p)


def segments_intersect(p1: XY, p2: XY, q1: XY, q2: XY) -> bool:
    """Отрезки p1p2 и q1q2 имеют общую точку (касание и наложение считаются пересечением)."""
    if dist(p1, p2) <= EPS:
        return point_on_segment(p1, q1, q2)
    if dist(q1, q2) <= EPS:
        return point_on_segment(q1, p1, p2)
    d1, d2, d3, d4 = _side(q1, q2, p1), _side(q1, q2, p2), _side(p1, p2, q1), _side(p1, p2, q2)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True
    return (
        (d1 == 0 and _within(q1, q2, p1)) or (d2 == 0 and _within(q1, q2, p2))
        or (d3 == 0 and _within(p1, p2, q1)) or (d4 == 0 and _within(p1, p2, q2))
    )


@dataclass(frozen=True)
class Zone:
    """Замкнутая зона обрушения: вершины в геодезических координатах (x — север, y — восток)."""
    vertices: tuple[XY, ...]

    def __post_init__(self) -> None:
        if len(self.vertices) < 3:
            raise ValueError("Зона должна иметь не менее трёх вершин")

    @classmethod
    def from_points(cls, points: list[Point]) -> "Zone":
        """Зона по вершинам полилинии; замыкающая вершина, повторяющая первую, отбрасывается."""
        vertices = [(p.x, p.y) for p in points]
        if len(vertices) > 1 and dist(vertices[0], vertices[-1]) <= EPS:
            vertices.pop()
        return cls(tuple(vertices))

    @property
    def edges(self) -> list[tuple[XY, XY]]:
        return list(zip(self.vertices, self.vertices[1:] + self.vertices[:1]))

    def contains(self, p: XY) -> bool:
        """Точка внутри зоны или на её границе."""
        if any(point_on_segment(p, a, b) for a, b in self.edges):
            return True
        inside = False
        for (x1, y1), (x2, y2) in self.edges:
            if (y1 > p[1]) != (y2 > p[1]) and p[0] < x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        return inside

    def touches_segment(self, a: XY, b: XY) -> bool:
        """Отрезок ab лежит в зоне, пересекает её границу или касается её."""
        xs, ys = [v[0] for v in self.vertices], [v[1] for v in self.vertices]
        if max(a[0], b[0]) < min(xs) - EPS or min(a[0], b[0]) > max(xs) + EPS:
            return False
        if max(a[1], b[1]) < min(ys) - EPS or min(a[1], b[1]) > max(ys) + EPS:
            return False
        return self.contains(a) or self.contains(b) or any(segments_intersect(a, b, u, v) for u, v in self.edges)
