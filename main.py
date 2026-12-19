from pathlib import Path

from loguru import logger

from src.export import export_results
from src.loaders import load_network, min_gyro_length_from_toml
from src.optimization import analyze_search
from src.precision import Accuracy, Precision, azimuth_scheme, polyline_scheme, predict_precision
from src.visualization import (
    plot_covariance_mpl, plot_covariance_plotly, plot_network_mpl, plot_network_plotly,
    plot_search_mpl, plot_search_plotly,
)

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений (новые гиростороны в них и на их границах не ставятся),
# например ROOT / "data" / "zones.dxf"
# ZONES_PATH: Path | None = None
ZONES_PATH: Path | None = ROOT / "data" / "Обрушения.dxf"
OUTPUT = ROOT / "output"
AZIMUTH_COUNT = 5


def log_sigma(title: str, precision: Precision) -> None:
    sigma = precision.sigma_p
    logger.info("{}: СКП положения средняя {:.3f} м, максимальная {:.3f} м", title, sigma.mean(), sigma.max())


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    log_sigma("Без азимутов", predict_precision(net, polyline_scheme(net), accuracy))

    # необязательно, из файла: add_azimuths_from_toml(net, CONFIG_PATH)
    report = analyze_search(net, polyline_scheme(net) + azimuth_scheme(net), accuracy, AZIMUTH_COUNT)
    for i, j in report.selection.sides:
        net.add_azimuth(i, j)
    logger.info("Выбранные стороны для гиро-азимутов: {}", report.selection.sides)

    observations = polyline_scheme(net) + azimuth_scheme(net)
    precision = predict_precision(net, observations, accuracy)
    log_sigma(f"С азимутами ({len(net.azimuths)} сторон)", precision)

    worst = min(precision.sides, key=lambda s: s.relative_denominator)
    logger.info("Худшая относительная погрешность длины: сторона {}–{}, {}", worst.i, worst.j, worst.relative)

    OUTPUT.mkdir(exist_ok=True)
    export_results(net, precision, OUTPUT)
    # plot_covariance_mpl(precision).savefig(OUTPUT / "covariance.png", dpi=200)
    plot_network_mpl(net, precision).savefig(OUTPUT / "network.png", dpi=200)
    plot_search_mpl(net, report).savefig(OUTPUT / "search.png", dpi=200)

    figures = {
        "network": plot_network_plotly(net, precision),
        "covariance": plot_covariance_plotly(precision),
        "search": plot_search_plotly(net, report),
    }
    for name, fig in figures.items():
        fig.write_html(OUTPUT / f"{name}.html", include_plotlyjs="cdn")
        fig.show()


if __name__ == "__main__":
    main()