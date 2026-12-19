from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger

from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml
from src.optimization import greedy_variants
from src.precision import Accuracy, azimuth_scheme, polyline_scheme
from src.visualization import plot_variants_mpl, plot_variants_plotly

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений (варианты считаются только по допустимым сторонам),
# например ROOT / "data" / "zones.dxf"
# ZONES_PATH: Path | None = None
ZONES_PATH: Path | None = ROOT / "data" / "Обрушения.dxf"
OUTPUT = ROOT / "output" / "variants"
STEPS = 10


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    add_azimuths_from_toml(net, CONFIG_PATH)

    steps = greedy_variants(net, polyline_scheme(net) + azimuth_scheme(net), accuracy, STEPS)
    for s in steps:
        logger.info("Шаг {}: выбрана {}, {} вариантов, лучший {:.3f} м, худший {:.3f} м", s.step, s.chosen, len(s.sigmas), s.best, s.sigmas.max())

    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_variants_mpl(steps).savefig(OUTPUT / "variants.png", dpi=200)
    plt.close("all")
    fig = plot_variants_plotly(steps)
    fig.write_html(OUTPUT / "variants.html", include_plotlyjs="cdn")
    fig.show()


if __name__ == "__main__":
    main()
