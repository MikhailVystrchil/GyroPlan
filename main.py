from pathlib import Path

from loguru import logger

from src.loaders import load_network

DXF_PATH = Path(__file__).parent / "data" / "network.dxf"


def main() -> None:
    net = load_network(DXF_PATH)
    logger.info("Исходные пункты: {}", sorted(net.known))


if __name__ == "__main__":
    main()
