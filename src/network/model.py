from dataclasses import dataclass, field

from src.geometry import Point


@dataclass
class Network:
    points: list[Point]
    known: set[int]
    traverses: list[list[int]]
    azimuths: list[tuple[int, int]] = field(default_factory=list)

    def add_azimuth(self, i: int, j: int) -> None:
        """Сторона i -> j с измеренным дирекционным углом (например, гироскопическим)."""
        self.azimuths.append((i, j))