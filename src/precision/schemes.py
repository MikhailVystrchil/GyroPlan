from collections import defaultdict

from src.network import Network

from .observations import AngleObs, AzimuthObs, DistanceObs, Observation


def polyline_scheme(net: Network) -> list[Observation]:
    """Вариант 1: каждая полилиния — отдельный ход; углы на внутренних вершинах как есть."""
    obs: list[Observation] = []
    for t in net.traverses:
        obs += [DistanceObs(a, b) for a, b in zip(t, t[1:])]
        obs += [AngleObs(b, a, c) for a, b, c in zip(t, t[1:], t[2:])]
    return obs


def pole_scheme(net: Network) -> list[Observation]:
    """Вариант 2: каждая сторона измерена один раз; в узлах углы измерены с одной станции от первого направления."""
    neighbors: dict[int, list[int]] = defaultdict(list)
    for t in net.traverses:
        for a, b in zip(t, t[1:]):
            if b not in neighbors[a]:
                neighbors[a].append(b)
                neighbors[b].append(a)
    obs: list[Observation] = [DistanceObs(a, b) for a, nbs in neighbors.items() for b in nbs if a < b]
    for p, nbs in neighbors.items():
        obs += [AngleObs(p, nbs[0], n) for n in nbs[1:]]
    return obs


def azimuth_scheme(net: Network) -> list[Observation]:
    """Дирекционные углы сторон, добавленных в сеть."""
    return [AzimuthObs(i, j) for i, j in net.azimuths]