from pathlib import Path

from loguru import logger

from src.experts import (
    COUNTS, NetworkBackend, evaluate, format_evaluation, format_summary, load_experts, write_ranking_csv,
)
from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml
from src.optimization import (
    GeneticStrategy, GreedyStrategy, GreedySwapStrategy, Sampling, SimulatedAnnealingStrategy,
)
from src.precision import Accuracy
from src.visualization import plot_expert_distribution_plotly

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений, например ROOT / "data" / "zones.dxf"
ZONES_PATH: Path | None = None
EXPERTS_DIR = ROOT / "data" / "experts"
OUTPUT = ROOT / "output"
# Сравнивать ли решения экспертов со случайными расстановками (выборка берётся из [distribution] config.toml);
# без этого график распределения не строится
COMPARE_WITH_RANDOM = True
SHOW_PLOT = True

# Подпись → стратегия оптимизатора; лучший результат из них служит эталоном
STRATEGIES = {
    "greedy": GreedyStrategy(),
    "swap": GreedySwapStrategy(),
    "annealing": SimulatedAnnealingStrategy(seed=0),
    "genetic": GeneticStrategy(seed=0),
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

    sampling = Sampling.from_toml(CONFIG_PATH) if COMPARE_WITH_RANDOM else None
    backend = NetworkBackend(net, accuracy, STRATEGIES, sampling)
    evaluations = evaluate(data.experts, backend)
    for evaluation in evaluations:
        print(*format_evaluation(evaluation), sep="\n", end="\n\n")
    print(*format_summary(evaluations), sep="\n")

    OUTPUT.mkdir(exist_ok=True)
    logger.info("Рейтинг сохранён: {}", write_ranking_csv(OUTPUT / "expert_ranking.csv", evaluations))

    distributions = {count: backend.distribution(count) for count in COUNTS}
    if any(distributions.values()):
        fig = plot_expert_distribution_plotly(evaluations, distributions)
        fig.write_html(OUTPUT / "expert_distribution.html", include_plotlyjs="cdn")
        if SHOW_PLOT:
            fig.show()
    else:
        logger.info("График распределения не построен: нет выборки расстановок")
    return 0 if data.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())