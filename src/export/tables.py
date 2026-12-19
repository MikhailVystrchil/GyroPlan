from pathlib import Path

from src.geometry import Direction
from src.network import Network
from src.precision import Precision

from .csv_io import write_csv


def export_points(net: Network, precision: Precision, path: str | Path) -> None:
    """Определяемые пункты: координаты, СКП и параметры эллипсов погрешностей."""
    rows = [
        (e.point_id, net.points[e.point_id].x, net.points[e.point_id].y, sx, sy, sp, e.a.m, e.b.m, e.azimuth.deg % 180)
        for e, sx, sy, sp in zip(precision.ellipses, precision.sigma_x, precision.sigma_y, precision.sigma_p)
    ]
    header = ["point_id", "x_m", "y_m", "sigma_x_m", "sigma_y_m", "sigma_p_m", "ellipse_a_m", "ellipse_b_m", "ellipse_azimuth_deg"]
    write_csv(path, header, rows)


def export_sides(net: Network, precision: Precision, path: str | Path) -> None:
    """Стороны: длина, дирекционный угол по координатам и погрешности после уравнивания."""
    rows = [
        (s.i, s.j, s.length.m, Direction(net.points[s.i], net.points[s.j]).azimuth.deg, s.sigma_length.m,
         s.relative_denominator, s.relative, s.sigma_azimuth.arcsec, s.azimuth_measured)
        for s in precision.sides
    ]
    header = ["i", "j", "length_m", "azimuth_deg", "sigma_length_m", "relative_denominator", "relative",
              "sigma_azimuth_arcsec", "azimuth_measured"]
    write_csv(path, header, rows)
