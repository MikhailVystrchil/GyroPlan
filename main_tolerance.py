from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger

from src.export import export_results
from src.loaders import load_network, min_gyro_length_from_toml
from src.optimization import Tolerance, analyze_search, select_for_tolerance
from src.precision import Accuracy, azimuth_scheme, polyline_scheme, predict_precision
from src.visualization import plot_network_mpl, plot_network_plotly, plot_search_mpl, plot_search_plotly

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений (новые гиростороны в них и на их границах не ставятся),
# например ROOT / "data" / "zones.dxf"
# ZONES_PATH: Path | None = None
ZONES_PATH: Path | None = ROOT / "data" / "Обрушения.dxf"
OUTPUT = ROOT / "output" / "tolerance"


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    tolerance = Tolerance.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))

    # необязательно, из файла: add_azimuths_from_toml(net, CONFIG_PATH)
    observations = polyline_scheme(net) + azimuth_scheme(net)
    result = select_for_tolerance(net, observations, accuracy, tolerance)

    if result.selection is None:
        logger.error(
            "Допуск {:.3f} м (СКП {:.3f} м) недостижим: даже с азимутами на всех допустимых сторонах наибольшая СКП {:.3f} м",
            tolerance.limit.m, tolerance.sigma.m, result.best_possible,
        )
        return
    if not result.selection.sides:
        logger.info("Допуск выполняется без дополнительных азимутов")
        return

    sides = result.selection.sides
    logger.info("Нужно {} сторон с азимутами: {}", len(sides), sides)
    report = analyze_search(net, observations, accuracy, len(sides), tolerance=tolerance.sigma.m)
    for i, j in sides:
        net.add_azimuth(i, j)

    precision = predict_precision(net, polyline_scheme(net) + azimuth_scheme(net), accuracy)
    sigma_max = precision.sigma_p.max()
    logger.info(
        "Наибольшая СКП {:.3f} м, предельная ({:g}σ) {:.3f} м при допуске {:.3f} м",
        sigma_max, tolerance.factor, tolerance.factor * sigma_max, tolerance.limit.m,
    )
    over = [(p, s) for p, s in zip(precision.point_ids, precision.sigma_p) if s > tolerance.sigma.m]
    logger.info("Пунктов с превышением допуска: {}", len(over))
    for p, s in sorted(over, key=lambda item: -item[1])[:10]:
        logger.warning("Пункт {}: СКП {:.3f} м, предельная {:.3f} м", p, s, tolerance.factor * s)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    export_results(net, precision, OUTPUT)
    plot_network_mpl(net, precision).savefig(OUTPUT / "network.png", dpi=200)
    plot_search_mpl(net, report).savefig(OUTPUT / "search.png", dpi=200)
    plt.close("all")

    for name, fig in {"network": plot_network_plotly(net, precision), "search": plot_search_plotly(net, report)}.items():
        fig.write_html(OUTPUT / f"{name}.html", include_plotlyjs="cdn")
        fig.show()


if __name__ == "__main__":
    main()
