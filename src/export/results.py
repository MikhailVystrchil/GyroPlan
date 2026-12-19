from pathlib import Path

from src.network import Network
from src.precision import Precision

from .matrices import export_covariance
from .tables import export_points, export_sides


def export_results(net: Network, precision: Precision, directory: str | Path) -> None:
    """Сохраняет points.csv, sides.csv и covariance.csv в каталог."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    export_points(net, precision, directory / "points.csv")
    export_sides(net, precision, directory / "sides.csv")
    export_covariance(precision, directory / "covariance.csv")
