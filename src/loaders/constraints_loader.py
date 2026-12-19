import tomllib
from pathlib import Path


def min_gyro_length_from_toml(path: str | Path) -> float:
    """Необязательно: `[constraints] min_gyro_side_m` — минимальная длина стороны для новых гиро-азимутов, м (по умолчанию 0)."""
    with open(path, "rb") as f:
        value = tomllib.load(f).get("constraints", {}).get("min_gyro_side_m", 0.0)
    if value < 0:
        raise ValueError(f"min_gyro_side_m не может быть отрицательным: {value}")
    return float(value)
