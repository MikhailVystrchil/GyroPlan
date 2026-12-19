from pathlib import Path

from src.loaders import load_network
from src.visualization import plot_sides_plotly

ROOT = Path(__file__).parent
DXF_PATH = ROOT / "data" / "network.dxf"
# Необязательно: DXF с замкнутыми полилиниями — зонами обрушений, например ROOT / "data" / "zones.dxf"
ZONES_PATH: Path | None = None
OUTPUT = ROOT / "output"


def main() -> None:
    net = load_network(DXF_PATH, ZONES_PATH)
    OUTPUT.mkdir(exist_ok=True)
    fig = plot_sides_plotly(net)
    fig.write_html(OUTPUT / "sides.html", include_plotlyjs="cdn")
    fig.show()


if __name__ == "__main__":
    main()
