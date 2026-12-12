from dataclasses import dataclass
from math import inf

from src.geometry import Angle, Azimuth, Distance


@dataclass(frozen=True)
class ErrorEllipse:
    """Эллипс погрешности пункта (1σ): полуоси a >= b и азимут большой полуоси."""
    point_id: int
    a: Distance
    b: Distance
    azimuth: Azimuth


@dataclass(frozen=True)
class SideError:
    """Погрешности стороны i–j после уравнивания: длины и дирекционного угла.

    Для стороны с измеренным дирекционным углом `sigma_azimuth` — уточнённое значение,
    учитывающее и измерение, и остальную сеть.
    """
    i: int
    j: int
    length: Distance
    sigma_length: Distance
    sigma_azimuth: Angle
    azimuth_measured: bool = False

    @property
    def relative_denominator(self) -> float:
        """N в относительной погрешности длины 1:N."""
        return self.length.m / self.sigma_length.m if self.sigma_length.m else inf

    @property
    def relative(self) -> str:
        return f"1:{self.relative_denominator:.0f}"
