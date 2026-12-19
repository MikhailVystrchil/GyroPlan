from pathlib import Path

from loguru import logger

from src.network import Network, build_network

from .dxf_reader import read_dxf
from .zones_loader import read_zones

MIN_VERTICES = 3


def load_network(path: str | Path, zones_path: str | Path | None = None) -> Network:
    """Сеть из DXF; необязательный DXF с замкнутыми полилиниями задаёт зоны обрушений."""
    polylines, circles = read_dxf(path)
    traverses = [p for p in polylines if len(p) >= MIN_VERTICES]
    logger.info("Отброшено полилиний (< {} вершин): {}", MIN_VERTICES, len(polylines) - len(traverses))
    net = build_network(traverses, circles)
    if zones_path is not None:
        net.zones = read_zones(zones_path)
    logger.info(
        "Сеть: {} пунктов, {} исходных, {} ходов, {} зон обрушений",
        len(net.points), len(net.known), len(net.traverses), len(net.zones),
    )
    return net
