import webbrowser
from pathlib import Path

from loguru import logger

from src.experts import load_experts
from src.loaders import load_network, min_gyro_length_from_toml
from src.visualization import write_expert_density_html

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.toml"
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений, например ROOT / "data" / "zones.dxf"
ZONES_PATH: Path | None = None
EXPERTS_DIR = ROOT / "data" / "experts"
OUTPUT = ROOT / "output"
# Начальный радиус ядра, м (СКО гауссова ядра); None — 4 % наибольшего размера сети
BANDWIDTH: float | None = None
# Границы ползунка радиуса, м; None — от ¼ до 4 начального радиуса
BANDWIDTH_RANGE: tuple[float, float] | None = None


def main() -> int:
    net = load_network(DXF_PATH, ZONES_PATH, min_gyro_length_from_toml(CONFIG_PATH))
    data = load_experts(EXPERTS_DIR, set(net.edges()))
    for issue in data.errors:
        logger.error("{}", issue)
    if not data.experts:
        logger.error("Нет корректных экспертов для построения плотности")
        return 1

    OUTPUT.mkdir(exist_ok=True)
    path = write_expert_density_html(OUTPUT / "expert_density.html", net, data.experts, bandwidth=BANDWIDTH, bandwidth_range=BANDWIDTH_RANGE)
    logger.info("Интерактивная карта плотности: {}", path)
    webbrowser.open(path.resolve().as_uri())
    return 0 if data.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
