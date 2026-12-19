from pathlib import Path

from loguru import logger

from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml
from src.optimization import (
    GeneticStrategy, GreedyStrategy, GreedySwapStrategy, SimulatedAnnealingStrategy, compare_strategies,
)
from src.precision import Accuracy, azimuth_scheme, polyline_scheme

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений, например ROOT / "data" / "zones.dxf"
ZONES_PATH: Path | None = None
# Число сторон не должно превышать число допустимых кандидатов (см. строку «Ограничения» в логе)
COUNT = 25

# Подпись → стратегия: можно добавлять несколько экземпляров с разными параметрами и зёрнами
STRATEGIES = {
    "greedy": GreedyStrategy(),
    "swap": GreedySwapStrategy(),
    "annealing": SimulatedAnnealingStrategy(iterations=20_000, seed=0),
    "annealing, 3 зерно": SimulatedAnnealingStrategy(iterations=20_000, seed=3),
    "annealing от жадного": SimulatedAnnealingStrategy(iterations=20_000, start=GreedyStrategy()),
    "genetic": GeneticStrategy(population=60, generations=100, seed=0),
    "genetic, большая популяция": GeneticStrategy(population=200, generations=200, seed=0),
}


def main() -> None:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    add_azimuths_from_toml(net, CONFIG_PATH)

    runs = compare_strategies(net, polyline_scheme(net) + azimuth_scheme(net), accuracy, COUNT, STRATEGIES)
    best = min(run.selection.max_sigma for run in runs)
    for run in sorted(runs, key=lambda r: r.selection.max_sigma):
        logger.info(
            "{:<28} максимум СКП {:.4f} м ({:+.2%} к лучшему), {:.2f} с, стороны {}",
            run.label, run.selection.max_sigma, run.selection.max_sigma / best - 1, run.seconds, run.selection.sides,
        )


if __name__ == "__main__":
    main()
