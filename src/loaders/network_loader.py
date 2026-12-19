from pathlib import Path

from loguru import logger

from src.network import Network, build_network

from .dxf_reader import read_dxf
from .zones_loader import read_zones

MIN_VERTICES = 3


def load_network(path: str | Path, zones_path: str | Path | None = None, min_gyro_length: float = 0.0) -> Network:
    """Сеть из DXF; необязательно: DXF с зонами обрушений и минимальная длина стороны для новых гиро-азимутов."""
    polylines, circles = read_dxf(path)
    traverses = [p for p in polylines if len(p) >= MIN_VERTICES]
    logger.info("Отброшено полилиний (< {} вершин): {}", MIN_VERTICES, len(polylines) - len(traverses))
    net = build_network(traverses, circles)
    if zones_path is not None:
        net.zones = read_zones(zones_path)
    net.min_gyro_length = min_gyro_length
    logger.info(
        "Сеть: {} пунктов, {} исходных, {} ходов, {} зон обрушений, минимальная длина гиростороны {:g} м",
        len(net.points), len(net.known), len(net.traverses), len(net.zones), net.min_gyro_length,
    )
    return net
