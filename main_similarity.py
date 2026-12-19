from pathlib import Path

from loguru import logger

from src.experts import (
    NetworkBackend, format_similarity, load_experts, overall_pairs, pair_similarities, write_similarity_csv,
)
from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml
from src.precision import Accuracy
from src.visualization import plot_similarity_plotly
from src.visualization.common import coordinates

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений, например ROOT / "data" / "zones.dxf"
ZONES_PATH: Path | None = None
EXPERTS_DIR = ROOT / "data" / "experts"
OUTPUT = ROOT / "output"

# Сдвиг сторон, который считается «заметным», м; None — 4 % наибольшего размера сети
LENGTH_SCALE: float | None = None
# Относительная разница наибольшей СКП, которая считается «заметной» (0.05 — 5 %)
QUALITY_SCALE = 0.05
# Сколько самых похожих пар выводить
TOP = 5
SHOW_PLOT = True


def main() -> int:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    add_azimuths_from_toml(net, CONFIG_PATH)

    data = load_experts(EXPERTS_DIR, set(net.edges()), set(net.placeable_edges()))
    for issue in data.issues:
        (logger.error if issue.level == "error" else logger.warning)("{}", issue)
    if len(data.experts) < 2:
        logger.error("Для сравнения нужно не менее двух корректных экспертов")
        return 1

    backend = NetworkBackend(net, accuracy)
    similarities = pair_similarities(
        coordinates(net), data.experts, lambda expert, count: backend.expert_sigma(expert.sides[count])[0],
        length_scale=LENGTH_SCALE, quality_scale=QUALITY_SCALE,
    )
    overall = overall_pairs(similarities)
    print(*format_similarity(similarities, overall, top=TOP), sep="\n")

    OUTPUT.mkdir(exist_ok=True)
    logger.info("Сходство всех пар сохранено: {}", write_similarity_csv(OUTPUT / "expert_similarity.csv", similarities))
    fig = plot_similarity_plotly(data.experts, similarities, overall)
    fig.write_html(OUTPUT / "expert_similarity.html", include_plotlyjs="cdn")
    if SHOW_PLOT:
        fig.show()
    return 0 if data.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())