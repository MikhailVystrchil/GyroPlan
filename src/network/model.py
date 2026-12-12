from dataclasses import dataclass

from src.geometry import Point


@dataclass
class Network:
    points: list[Point]
    known: set[int]
    traverses: list[list[int]]