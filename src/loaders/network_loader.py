from pathlib import Path

from loguru import logger

from src.network import Network, build_network

from .dxf_reader import read_dxf

MIN_VERTICES = 3


def load_network(path: str | Path) -> Network:
    polylines, circles = read_dxf(path)
    traverses = [p for p in polylines if len(p) >= MIN_VERTICES]
    logger.info("Отброшено полилиний (< {} вершин): {}", MIN_VERTICES, len(polylines) - len(traverses))
    net = build_network(traverses, circles)
    logger.info("Сеть: {} пунктов, {} исходных, {} ходов", len(net.points), len(net.known), len(net.traverses))
    return net
