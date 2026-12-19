from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger

from src.export import export_results
from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml
from src.optimization import Tolerance, analyze_search, compare_with_ideal, select_for_tolerance
from src.precision import Accuracy, azimuth_scheme, polyline_scheme, predict_precision
from src.visualization import plot_network_mpl, plot_network_plotly, plot_search_mpl, plot_search_plotly

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений (новые гиростороны в них и на их границах не ставятся;
# ранее определённые стороны в зонах учитываются), например ROOT / "data" / "zones.dxf"
# ZONES_PATH: Path | None = None
ZONES_PATH: Path | None = ROOT / "data" / "Обрушения.dxf"
OUTPUT = ROOT / "output" / "existing"

# None — число добавляемых сторон подбирается по допуску из config.toml; число — добавить ровно столько сторон
ADDITIONAL_COUNT: int | None = None


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    tolerance = Tolerance.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))

    existing = add_azimuths_from_toml(net, CONFIG_PATH)
    if not existing:
        logger.warning("В config.toml нет [azimuths].sides: расчёт без ранее определённых сторон")
    logger.info("Учтено ранее определённых сторон: {} {}", len(existing), existing)

    observations = polyline_scheme(net) + azimuth_scheme(net)
    if ADDITIONAL_COUNT is None:
        result = select_for_tolerance(net, observations, accuracy, tolerance)
        if result.selection is None:
            logger.error(
                "Допуск {:.3f} м (СКП {:.3f} м) недостижим: даже с азимутами на всех допустимых сторонах наибольшая СКП {:.3f} м",
                tolerance.limit.m, tolerance.sigma.m, result.best_possible,
            )
            return
        count = len(result.selection.sides)
        if count == 0:
            logger.info("Допуск выполняется с ранее определёнными сторонами, добавлять ничего не нужно")
            return
        bare = replace(net, azimuths=[])
        fresh = select_for_tolerance(bare, polyline_scheme(bare), accuracy, tolerance)
        logger.info(
            "Допуск: нужно добавить {} сторон к {} имеющимся (с нуля потребовалось бы {})",
            count, len(existing), len(fresh.selection.sides) if fresh.selection else "—",
        )
    else:
        count = ADDITIONAL_COUNT

    report = analyze_search(net, observations, accuracy, count, tolerance=tolerance.sigma.m)
    added = report.selection.sides
    logger.info("Добавляемые стороны: {}", added)

    comparison = compare_with_ideal(net, accuracy, added)
    logger.info(
        "Наибольшая СКП: без азимутов {:.3f} м; с {} имеющимися {:.3f} м (оптимально размещённые они дали бы {:.3f} м)",
        comparison.sigma_none, len(existing), comparison.sigma_existing, comparison.sigma_existing_ideal,
    )
    logger.info(
        "С добавленными: {:.3f} м; те же {} сторон, оптимально размещённые с нуля, дали бы {:.3f} м",
        comparison.sigma_total, len(existing) + len(added), comparison.sigma_total_ideal,
    )

    for i, j in added:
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
