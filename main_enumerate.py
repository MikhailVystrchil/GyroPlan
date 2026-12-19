import os
from pathlib import Path

from loguru import logger

from src.experts import NetworkBackend, load_experts
from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml
from src.optimization import GreedySwapStrategy, enumerate_combinations, format_enumeration
from src.optimization.problem import build_problem
from src.precision import Accuracy, azimuth_scheme, polyline_scheme

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений, например ROOT / "data" / "zones.dxf"
ZONES_PATH: Path | None = None
EXPERTS_DIR = ROOT / "data" / "experts"
OUTPUT = ROOT / "output"

COUNT = 5  # сколько сторон перебирать
WORKERS = None  # число процессов; None — по числу ядер
TOP = 1_000_000  # сколько лучших вариантов хранить
# Файл состояния: после Ctrl+C перебор продолжится с того же места при повторном запуске
CHECKPOINT = OUTPUT / f"enumeration_{COUNT}.pkl"


def main() -> int:
    accuracy = Accuracy.from_toml(CONFIG_PATH)
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    add_azimuths_from_toml(net, CONFIG_PATH)
    observations = polyline_scheme(net) + azimuth_scheme(net)
    problem = build_problem(net, observations, accuracy)

    # Пороги для подсчёта «сколько комбинаций лучше»: оптимизатор и решения экспертов на то же число сторон
    thresholds = {"оптимизатор (swap)": problem.sigma(GreedySwapStrategy().select(problem, COUNT).chosen)}
    data = load_experts(EXPERTS_DIR, set(net.edges()), set(net.placeable_edges())) if EXPERTS_DIR.exists() else None
    if data is not None:
        backend = NetworkBackend(net, accuracy)
        for expert in data.experts:
            if expert.gave(COUNT):
                thresholds[f"{expert.name} ({expert.status})"] = backend.expert_sigma(expert.sides[COUNT])[0]

    OUTPUT.mkdir(exist_ok=True)
    workers = WORKERS or os.cpu_count()
    logger.info("Допустимых сторон: {}, перебор {} сторон, процессов: {}", len(problem.sides), COUNT, workers)
    result = enumerate_combinations(problem, COUNT, thresholds, workers=workers, top=TOP, checkpoint=CHECKPOINT)
    print(*format_enumeration(result, problem), sep="\n")
    return 0 if result.complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
