import tomllib
from pathlib import Path

from src.network import Network


def add_azimuths_from_toml(net: Network, path: str | Path) -> None:
    """Необязательно: добавляет в сеть стороны из секции [azimuths] sides = [[i, j], ...]."""
    with open(path, "rb") as f:
        sides = tomllib.load(f).get("azimuths", {}).get("sides", [])
    for i, j in sides:
        net.add_azimuth(i, j)