from pathlib import Path

from loguru import logger

from src.experts import (
    COUNTS, format_refinement, format_refinement_summary, load_experts, refine_experts, write_refinement_csv,
)
from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml
from src.optimization import GreedySwapStrategy, SimulatedAnnealingStrategy
from src.precision import Accuracy, azimuth_scheme, polyline_scheme

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений, например ROOT / "data" / "zones.dxf"
ZONES_PATH: Path | None = None
EXPERTS_DIR = ROOT / "data" / "experts"
OUTPUT = ROOT / "output"

# Для каких вариантов считать (можно оставить один, например (5,), чтобы быстро проверить)
VARIANTS = COUNTS
# Заменять ли недопустимые стороны эксперта (зоны, короткие, уже измеренные) жадным дополнением; иначе эксперт пропускается
REPAIR = True
# Сколько спусков из случайных наборов запустить для сравнения (0 — не запускать)
RANDOM_STARTS = 5
# Предел числа итераций одного спуска (защита от слишком долгих запусков)
MAX_ITERATIONS = 500
# Эталон: точный перебор, если сочетаний немного, иначе лучшее из этих стратегий (и из самих спусков)
STRATEGIES = {
    "swap": GreedySwapStrategy(),
    "annealing": SimulatedAnnealingStrategy(seed=0, iterations=10_000),
}


def main() -> int:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    add_azimuths_from_toml(net, CONFIG_PATH)

    data = load_experts(EXPERTS_DIR, set(net.edges()), set(net.placeable_edges()))
    for issue in data.issues:
        (logger.error if issue.level == "error" else logger.warning)("{}", issue)
    if not data.experts:
        logger.error("Нет корректных экспертов")
        return 1

    reports = refine_experts(
        net, polyline_scheme(net) + azimuth_scheme(net), accuracy, data.experts, counts=VARIANTS,
        strategies=STRATEGIES, repair=REPAIR, random_starts=RANDOM_STARTS, max_iterations=MAX_ITERATIONS,
    )
    for report in reports:
        print(*format_refinement(report), sep="\n", end="\n\n")
    print(*format_refinement_summary(reports), sep="\n")

    OUTPUT.mkdir(exist_ok=True)
    logger.info("Результаты сохранены: {}", write_refinement_csv(OUTPUT / "expert_refinement.csv", reports))
    return 0 if data.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())