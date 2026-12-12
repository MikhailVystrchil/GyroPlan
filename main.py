from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger

from src.loaders import load_network
from src.precision import Accuracy, polyline_scheme, predict_precision
from src.visualization import plot_network

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
PNG_PATH = ROOT / "output" / "network.png"


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    logger.info("Точность: длины {} м, углы {}″", accuracy.distance.m, accuracy.angle.arcsec)
    net = load_network(DXF_PATH)
    precision = predict_precision(net, polyline_scheme(net), accuracy)
    sigma = precision.sigma_p
    logger.info("СКП положения: средняя {:.3f} м, максимальная {:.3f} м", sigma.mean(), sigma.max())
    fig = plot_network(net, precision)
    PNG_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(PNG_PATH, dpi=200)
    plt.show()


if __name__ == "__main__":
    main()