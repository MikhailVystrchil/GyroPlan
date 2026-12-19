import tomllib
from pathlib import Path

from .model import Network


def add_azimuths_from_toml(net: Network, path: str | Path) -> list[tuple[int, int]]:
    """Добавляет в сеть ранее определённые стороны из `[azimuths] sides = [[i, j], ...]` и возвращает их."""
    with open(path, "rb") as f:
        sides = tomllib.load(f).get("azimuths", {}).get("sides", [])
    edges = set(net.edges())
    added: list[tuple[int, int]] = []
    for i, j in sides:
        key = tuple(sorted((i, j)))
        if key not in edges:
            raise ValueError(f"Сторона {i}–{j} из конфигурации отсутствует в сети")
        if key in {tuple(sorted(s)) for s in net.azimuths}:
            raise ValueError(f"Сторона {i}–{j} указана повторно")
        net.add_azimuth(i, j)
        added.append((i, j))
    return added
