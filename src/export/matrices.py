from pathlib import Path

from src.precision import Precision

from .csv_io import write_csv


def export_covariance(precision: Precision, path: str | Path, normalize: bool = False) -> None:
    """Ковариационная (или корреляционная) матрица с подписями x<id>, y<id> по строкам и столбцам."""
    matrix = precision.correlation if normalize else precision.cov
    write_csv(path, ["", *precision.labels], ([label, *row] for label, row in zip(precision.labels, matrix)))
