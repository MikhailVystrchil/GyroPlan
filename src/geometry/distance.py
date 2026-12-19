from dataclasses import dataclass


@dataclass(frozen=True)
class Distance:
    m: float
