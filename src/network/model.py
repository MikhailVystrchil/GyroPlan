from dataclasses import dataclass, field
from math import dist

from src.geometry import Point

from .zones import Zone


@dataclass
class Network:
    points: list[Point]
    known: set[int]
    traverses: list[list[int]]
    azimuths: list[tuple[int, int]] = field(default_factory=list)
    zones: list[Zone] = field(default_factory=list)
    min_gyro_length: float = 0.0  # м: на более коротких сторонах новые гиро-азимуты ставить нельзя

    def add_azimuth(self, i: int, j: int) -> None:
        """Сторона i -> j с измеренным дирекционным углом (например, гироскопическим)."""
        self.azimuths.append((i, j))

    def edges(self) -> list[tuple[int, int]]:
        """Уникальные стороны сети в виде пар (i, j), i < j."""
        return sorted({tuple(sorted(e)) for t in self.traverses for e in zip(t, t[1:])})

    def side_length(self, i: int, j: int) -> float:
        """Длина стороны i–j по координатам пунктов, м."""
        a, b = self.points[i], self.points[j]
        return dist((a.x, a.y), (b.x, b.y))

    def unmeasured_edges(self) -> list[tuple[int, int]]:
        """Стороны, на которых дирекционный угол ещё не измерен."""
        measured = {tuple(sorted(s)) for s in self.azimuths}
        return [e for e in self.edges() if e not in measured]

    def is_forbidden(self, i: int, j: int) -> bool:
        """Сторона лежит в зоне обрушения или пересекает её границу: новый азимут на ней измерять нельзя."""
        a, b = (self.points[i].x, self.points[i].y), (self.points[j].x, self.points[j].y)
        return any(zone.touches_segment(a, b) for zone in self.zones)

    def is_too_short(self, i: int, j: int) -> bool:
        """Сторона короче минимальной длины для гироскопического ориентирования (равная длина допустима)."""
        return self.side_length(i, j) < self.min_gyro_length - 1e-9

    def placeable_edges(self) -> list[tuple[int, int]]:
        """Стороны для новых азимутов: без измеренного угла, вне зон обрушений и не короче минимальной длины."""
        return [e for e in self.unmeasured_edges() if not self.is_forbidden(*e) and not self.is_too_short(*e)]
