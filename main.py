from pathlib import Path

from loguru import logger

from src.export import export_results
from src.loaders import load_network
from src.precision import Accuracy, Precision, azimuth_scheme, polyline_scheme, predict_precision
from src.visualization import (
    plot_covariance_mpl, plot_covariance_plotly, plot_network_mpl, plot_network_plotly,
)

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
OUTPUT = ROOT / "output"


def log_sigma(title: str, precision: Precision) -> None:
    sigma = precision.sigma_p
    logger.info("{}: СКП положения средняя {:.3f} м, максимальная {:.3f} м", title, sigma.mean(), sigma.max())


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH)
    log_sigma("Без азимутов", predict_precision(net, polyline_scheme(net), accuracy))

    net.add_azimuth(59, 60)
    net.add_azimuth(50, 51)
    # необязательно, из файла: add_azimuths_from_toml(net, CONFIG_PATH)

    observations = polyline_scheme(net) + azimuth_scheme(net)
    precision = predict_precision(net, observations, accuracy)
    log_sigma(f"С азимутами ({len(net.azimuths)} сторон)", precision)

    worst = min(precision.sides, key=lambda s: s.relative_denominator)
    logger.info("Худшая относительная погрешность длины: сторона {}–{}, {}", worst.i, worst.j, worst.relative)

    OUTPUT.mkdir(exist_ok=True)
    export_results(net, precision, OUTPUT)
    plot_covariance_mpl(precision).savefig(OUTPUT / "covariance.png", dpi=200)
    plot_network_mpl(net, precision).savefig(OUTPUT / "network.png", dpi=200)

    network_fig = plot_network_plotly(net, precision)
    covariance_fig = plot_covariance_plotly(precision)
    network_fig.write_html(OUTPUT / "network.html", include_plotlyjs="cdn")
    covariance_fig.write_html(OUTPUT / "covariance.html", include_plotlyjs="cdn")
    network_fig.show()
    covariance_fig.show()


if __name__ == "__main__":
    main()