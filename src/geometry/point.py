from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    """Пункт в геодезической системе: x — на север, y — на восток."""
    x: float
    y: float
