from pathlib import Path

from loguru import logger

from src.experts import format_stats, load_experts, summarize
from src.loaders import load_network, min_gyro_length_from_toml
from src.network import add_azimuths_from_toml

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений, например ROOT / "data" / "zones.dxf"
ZONES_PATH: Path | None = None
EXPERTS_DIR = ROOT / "data" / "experts"
TOP_SIDES = 10  # сколько самых частых сторон выводить для каждого варианта


def main() -> int:
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    add_azimuths_from_toml(net, CONFIG_PATH)
    data = load_experts(EXPERTS_DIR, set(net.edges()), set(net.placeable_edges()))

    for issue in data.issues:
        (logger.error if issue.level == "error" else logger.warning)("{}", issue)
    logger.info(
        "Файлов: {}, корректных экспертов: {}, ошибок: {}, предупреждений: {}",
        data.files, len(data.experts), len(data.errors), len(data.warnings),
    )
    if data.experts:
        for line in format_stats(summarize(data.experts, TOP_SIDES)):
            logger.info("{}", line)
    return 0 if data.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
