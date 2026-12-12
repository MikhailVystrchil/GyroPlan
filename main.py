from pathlib import Path

from loguru import logger

from src.loaders import load_network
from src.precision import Accuracy, polyline_scheme, predict_precision
from src.visualization import plot_network_mpl, plot_network_plotly

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
OUTPUT = ROOT / "output"


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    logger.info("Точность: длины {} м, углы {}″", accuracy.distance.m, accuracy.angle.arcsec)
    net = load_network(DXF_PATH)
    precision = predict_precision(net, polyline_scheme(net), accuracy)
    sigma = precision.sigma_p
    logger.info("СКП положения: средняя {:.3f} м, максимальная {:.3f} м", sigma.mean(), sigma.max())

    OUTPUT.mkdir(exist_ok=True)
    plot_network_mpl(net, precision).savefig(OUTPUT / "network.png", dpi=200)
    fig = plot_network_plotly(net, precision)
    fig.write_html(OUTPUT / "network.html", include_plotlyjs="cdn")
    fig.show()


if __name__ == "__main__":
    main()