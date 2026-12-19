import csv
from collections.abc import Iterable
from pathlib import Path

from loguru import logger


def write_csv(path: str | Path, header: list[str], rows: Iterable[Iterable]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    logger.info("Сохранено: {}", path)
