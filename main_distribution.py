from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger

from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml
from src.optimization import Sampling, sigma_distribution
from src.precision import Accuracy, azimuth_scheme, polyline_scheme
from src.visualization import plot_distribution_mpl, plot_distribution_plotly

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений (расстановки считаются только по допустимым сторонам),
# например ROOT / "data" / "zones.dxf"
# ZONES_PATH: Path | None = None
ZONES_PATH: Path | None = ROOT / "data" / "Обрушения.dxf"
OUTPUT = ROOT / "output" / "distribution"
# Число сторон не должно превышать число допустимых кандидатов (см. строку «Ограничения» в логе)
COUNTS = (1, 2, 3, 5, 7)
BANDS = (0.01, 0.05, 0.10)


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    sampling = Sampling.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    add_azimuths_from_toml(net, CONFIG_PATH)
    observations = polyline_scheme(net) + azimuth_scheme(net)
    logger.info("Выборка: {:,} расстановок (полный перебор при числе сочетаний до {:,})", sampling.samples, sampling.exact_limit)

    dists = []
    for k in COUNTS:
        try:
            dists.append(sigma_distribution(net, observations, accuracy, k, sampling))
        except ValueError as error:
            logger.warning("Пропущено {} сторон: {}", k, error)
    if not dists:
        logger.error("Ни одно из чисел сторон {} не выполнимо при заданных ограничениях", COUNTS)
        return

    for d in dists:
        kind = "полный перебор" if d.exact else f"выборка {len(d.sigmas):,}"
        logger.info("{} сторон: {:,} расстановок ({}), оптимум {:.3f} м, жадный {:.3f} м, медиана {:.3f} м",
                    d.count, d.total, kind, d.optimum, d.greedy, float(d.sigmas[len(d.sigmas) // 2]))
        for rel in BANDS:
            low, high = d.interval(rel)
            logger.info("  не хуже оптимума на {:.0%}: {:.3g} % (95 %: {:.3g}–{:.3g} %), около {:,.0f} расстановок",
                        rel, 100 * d.share(rel), 100 * low, 100 * high, d.variants(rel))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_distribution_mpl(dists).savefig(OUTPUT / "distribution.png", dpi=200)
    plt.close("all")
    fig = plot_distribution_plotly(dists)
    fig.write_html(OUTPUT / "distribution.html", include_plotlyjs="cdn")
    fig.show()


if __name__ == "__main__":
    main()