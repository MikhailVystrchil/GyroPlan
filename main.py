from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger

from src.loaders import load_network
from src.visualization import plot_network

ROOT = Path(__file__).parent
DXF_PATH = ROOT / "data" / "network.dxf"
PNG_PATH = ROOT / "output" / "network.png"


def main() -> None:
    net = load_network(DXF_PATH)
    fig = plot_network(net)
    PNG_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(PNG_PATH, dpi=200)
    logger.info("График сохранён: {}", PNG_PATH)
    plt.show()


if __name__ == "__main__":
    main()
