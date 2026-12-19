import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .model import COUNTS, Expert, Side

TOL = 1e-9  # м: значения СКП, различающиеся меньше, считаются равными


@dataclass(frozen=True)
class OptimizerRun:
    """Результат одной стратегии оптимизатора: подпись, наибольшая СКП, стороны и время расчёта."""
    label: str
    sigma: float
    sides: list[Side]
    seconds: float


@dataclass(frozen=True)
class ExpertResult:
    """Оценка решения эксперта: наибольшая СКП положения, место, отставание и сравнение со случайным выбором."""
    expert: Expert
    sigma: float
    rank: int
    gap: float | None  # σ / σ лучшего оптимизатора − 1; None, если оптимизатор недоступен
    better_than_random: float | None  # доля случайных расстановок, худших, чем у эксперта
    new_sides: int  # сколько сторон эксперта новые (не измерены ранее)


@dataclass(frozen=True)
class Evaluation:
    """Оценка всех решений на заданное число сторон: рейтинг экспертов и результаты оптимизатора."""
    count: int
    baseline: float
    experts: list[ExpertResult]
    optimizers: list[OptimizerRun]
    note: str = ""

    @property
    def best_optimizer(self) -> OptimizerRun | None:
        return self.optimizers[0] if self.optimizers else None


class Backend(Protocol):
    """Источник расчётов: СКП решения эксперта, прогон оптимизатора и случайные расстановки."""

    baseline: float

    def expert_sigma(self, sides: Sequence[Side]) -> tuple[float, int]:
        """Наибольшая СКП после добавления сторон и число действительно новых сторон."""

    def optimizers(self, count: int) -> list[OptimizerRun]:
        """Прогон стратегий; ValueError, если допустимых сторон меньше `count`."""

    def random_sigmas(self, count: int) -> np.ndarray | None:
        """СКП случайных расстановок или None, если сравнение не нужно или невозможно."""


def evaluate(experts: Sequence[Expert], backend: Backend, counts: Sequence[int] = COUNTS) -> list[Evaluation]:
    """Проверяет решения экспертов, ранжирует по наибольшей СКП (меньше — лучше) и сравнивает с оптимизатором."""
    evaluations = []
    for count in counts:
        given = [e for e in experts if e.gave(count)]
        if not given:
            continue
        note = ""
        try:
            runs = sorted(backend.optimizers(count), key=lambda run: run.sigma)
        except ValueError as error:
            runs, note = [], str(error)
        best = runs[0].sigma if runs else None
        pool = backend.random_sigmas(count)
        scored = [(e, *backend.expert_sigma(e.sides[count])) for e in given]
        results = [
            ExpertResult(
                e, sigma, 1 + sum(other < sigma - TOL for _, other, _ in scored),
                None if best is None else sigma / best - 1,
                None if pool is None else float((pool > sigma + TOL).mean()), new,
            )
            for e, sigma, new in sorted(scored, key=lambda item: (item[1], item[0].file))
        ]
        evaluations.append(Evaluation(count, backend.baseline, results, runs, note))
    return evaluations


def group_gaps(
    evaluations: Sequence[Evaluation], key: Callable[[Expert], str],
) -> dict[str, dict[int, tuple[float, int]]]:
    """Среднее отставание от оптимизатора и число экспертов по группам (статус, специальность) для каждого варианта."""
    groups: dict[str, dict[int, tuple[float, int]]] = {}
    for evaluation in evaluations:
        by_group: dict[str, list[float]] = {}
        for result in evaluation.experts:
            if result.gap is not None:
                by_group.setdefault(key(result.expert), []).append(result.gap)
        for group, gaps in by_group.items():
            groups.setdefault(group, {})[evaluation.count] = (sum(gaps) / len(gaps), len(gaps))
    return dict(sorted(groups.items()))


def overall_ranking(evaluations: Sequence[Evaluation]) -> list[tuple[Expert, float, int]]:
    """Сводный рейтинг: среднее отставание эксперта от оптимизатора по всем его вариантам и число вариантов."""
    gaps: dict[str, list[float]] = {}
    experts: dict[str, Expert] = {}
    for evaluation in evaluations:
        for result in evaluation.experts:
            if result.gap is not None:
                gaps.setdefault(result.expert.file, []).append(result.gap)
                experts[result.expert.file] = result.expert
    rows = [(experts[file], sum(values) / len(values), len(values)) for file, values in gaps.items()]
    return sorted(rows, key=lambda row: (row[1], row[0].file))


def format_evaluation(evaluation: Evaluation) -> list[str]:
    """Строки для вывода рейтинга экспертов и результатов оптимизатора по одному варианту."""
    lines = [f"Вариант на {evaluation.count} сторон (без новых азимутов {evaluation.baseline:.4f} м)"]
    for run in evaluation.optimizers:
        lines.append(f"  оптимизатор {run.label:<26} {run.sigma:.4f} м  {run.seconds:6.2f} с")
    if evaluation.note:
        lines.append(f"  оптимизатор недоступен: {evaluation.note}")
    lines.append(f"  {'№':>2}  {'Эксперт':<26}{'Статус':<10}{'Специальность':<26}{'СКП, м':>8}{'к оптим.':>10}{'лучше случ.':>13}  Примечание")
    for result in evaluation.experts:
        e = result.expert
        gap = "—" if result.gap is None else f"{result.gap:+.1%}"
        rnd = "—" if result.better_than_random is None else f"{result.better_than_random:.0%}"
        notes = []
        if result.gap is not None and result.gap < -TOL:
            notes.append("лучше оптимизатора")
        if result.new_sides < evaluation.count:
            notes.append(f"новых сторон {result.new_sides}")
        lines.append(
            f"  {result.rank:>2}  {e.name:<26}{e.status:<10}{e.specialty:<26}{result.sigma:>8.4f}{gap:>10}{rnd:>13}  {'; '.join(notes)}"
        )
    return lines


def format_summary(evaluations: Sequence[Evaluation]) -> list[str]:
    """Сводка: общий рейтинг и среднее отставание от оптимизатора по статусам и специальностям."""
    lines = []
    ranking = overall_ranking(evaluations)
    if ranking:
        lines.append("Сводный рейтинг (среднее отставание от лучшего оптимизатора по вариантам эксперта):")
        for place, (expert, gap, variants) in enumerate(ranking, start=1):
            lines.append(f"  {place:>2}. {expert.name:<26}{expert.status:<10}{gap:+8.1%}  (вариантов: {variants})")
    counts = [evaluation.count for evaluation in evaluations]
    for title, key in (("статусам", lambda e: e.status), ("специальностям", lambda e: e.specialty)):
        groups = group_gaps(evaluations, key)
        if groups:
            lines.append(f"Среднее отставание от оптимизатора по {title}:")
            for group, by_count in groups.items():
                cells = ", ".join(
                    f"{c}: {by_count[c][0]:+.1%} (n={by_count[c][1]})" for c in counts if c in by_count
                )
                lines.append(f"  {group:<26}{cells}")
    return lines


def ranking_rows(evaluations: Sequence[Evaluation]) -> list[dict]:
    """Строки для CSV: по одной на эксперта и вариант."""
    rows = []
    for evaluation in evaluations:
        best = evaluation.best_optimizer
        for result in evaluation.experts:
            e = result.expert
            rows.append({
                "вариант": evaluation.count, "место": result.rank, "файл": e.file, "эксперт": e.name, "статус": e.status,
                "специальность": e.specialty, "СКП, м": round(result.sigma, 6),
                "отставание от оптимизатора": None if result.gap is None else round(result.gap, 6),
                "лучше случайных": None if result.better_than_random is None else round(result.better_than_random, 4),
                "новых сторон": result.new_sides, "лучший оптимизатор": best.label if best else "",
                "СКП оптимизатора, м": round(best.sigma, 6) if best else None,
            })
    return rows


def write_ranking_csv(path: str | Path, evaluations: Sequence[Evaluation]) -> Path:
    """Сохраняет рейтинг в CSV (UTF-8 с BOM, разделитель «;» — открывается в Excel)."""
    rows = ranking_rows(evaluations)
    path = Path(path)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["вариант"], delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return path
