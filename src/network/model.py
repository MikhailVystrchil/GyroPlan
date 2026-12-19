from dataclasses import dataclass, field

from src.geometry import Point

from .zones import Zone


@dataclass
class Network:
    points: list[Point]
    known: set[int]
    traverses: list[list[int]]
    azimuths: list[tuple[int, int]] = field(default_factory=list)
    zones: list[Zone] = field(default_factory=list)

    def add_azimuth(self, i: int, j: int) -> None:
        """Сторона i -> j с измеренным дирекционным углом (например, гироскопическим)."""
        self.azimuths.append((i, j))

    def edges(self) -> list[tuple[int, int]]:
        """Уникальные стороны сети в виде пар (i, j), i < j."""
        return sorted({tuple(sorted(e)) for t in self.traverses for e in zip(t, t[1:])})

    def unmeasured_edges(self) -> list[tuple[int, int]]:
        """Стороны, на которых дирекционный угол ещё не измерен."""
        measured = {tuple(sorted(s)) for s in self.azimuths}
        return [e for e in self.edges() if e not in measured]

    def is_forbidden(self, i: int, j: int) -> bool:
        """Сторона лежит в зоне обрушения или пересекает её границу: новый азимут на ней измерять нельзя."""
        a, b = (self.points[i].x, self.points[i].y), (self.points[j].x, self.points[j].y)
        return any(zone.touches_segment(a, b) for zone in self.zones)

    def placeable_edges(self) -> list[tuple[int, int]]:
        """Стороны, на которых можно располагать новые азимуты: без измеренного угла и вне зон обрушений."""
        return [e for e in self.unmeasured_edges() if not self.is_forbidden(*e)]
