import csv
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from loguru import logger

from src.network import Network
from src.optimization import (
    ExhaustiveStrategy, GeneticStrategy, GreedySwapStrategy, SelectionStrategy, SimulatedAnnealingStrategy,
    resolve_strategy,
)
from src.optimization.problem import Problem, build_problem
from src.precision import Accuracy
from src.precision.observations import Observation

from .model import COUNTS, STATUSES, Expert, Side

RTOL = 1e-6  # относительная точность, с которой СКП считается достигшей эталонного минимума


@dataclass(frozen=True)
class Descent:
    """Спуск из начального набора: итоговый набор, СКП по итерациям (первая — старт) и затраты."""
    final: list[int]
    sigmas: list[float]
    iterations: int
    evaluations: int
    seconds: float


@dataclass(frozen=True)
class Refinement:
    """Что получилось из решения эксперта после оптимизации: дошёл ли до минимума и за сколько итераций."""
    expert: Expert
    count: int
    start_sigma: float
    final_sigma: float
    iterations: int
    evaluations: int
    seconds: float
    converged: bool
    excess: float  # итоговая СКП / эталонная − 1
    replaced: int  # сколько сторон старта заменено «ремонтом» (недопустимые или уже измеренные)
    changed: int  # сколько сторон изменила оптимизация
    sigmas: list[float]
    final_sides: list[Side]


@dataclass(frozen=True)
class RefinementReport:
    """Результаты для одного числа сторон: эталон, спуски из решений экспертов и из случайных наборов."""
    count: int
    reference_sigma: float | None
    reference_kind: str
    reference_sides: list[Side]
    runs: list[Refinement]
    random_iterations: list[int]
    random_converged: int
    note: str = ""


def descend(p: Problem, start: Sequence[int], max_iterations: int = 1000, steepest: bool = False) -> Descent:
    """Спуск по заменам одной стороны до локального минимума. Итерация — одна принятая замена.

    По умолчанию обход позиций: для каждой стороны набора берётся лучшая из всех возможных замен и принимается, если
    она снижает наибольшую СКП; проходы повторяются, пока замены есть (быстро: одна оценка кандидатов на замену).
    При `steepest=True` на каждой итерации выбирается лучшая замена из всех позиций сразу (в k раз больше оценок
    на итерацию, зато самый короткий путь). Минимум в обоих случаях один и тот же: ни одна одиночная замена не помогает.
    """
    began = perf_counter()
    chosen = list(start)
    current = p.variance(chosen)
    sigmas = [current**0.5]
    evaluations = 0

    def best_replacement(pos: int) -> tuple[float, int]:
        nonlocal evaluations
        rest = chosen[:pos] + chosen[pos + 1 :]
        variances = p.candidate_variances(rest)
        variances[rest] = np.inf
        variances[chosen[pos]] = np.inf
        evaluations += len(p.sides) - len(chosen)
        c = int(variances.argmin())
        return float(variances[c]), c

    while len(sigmas) - 1 < max_iterations:
        if steepest:
            options = [(*best_replacement(pos), pos) for pos in range(len(chosen))]
            variance, c, pos = min(options)
            if variance >= current * (1 - 1e-9):
                break
            chosen[pos] = c
            current = p.variance(chosen)
            sigmas.append(current**0.5)
        else:
            improved = False
            for pos in range(len(chosen)):
                variance, c = best_replacement(pos)
                if variance < current * (1 - 1e-9) and len(sigmas) - 1 < max_iterations:
                    chosen[pos] = c
                    current = p.variance(chosen)
                    sigmas.append(current**0.5)
                    improved = True
            if not improved:
                break
    return Descent(chosen, sigmas, len(sigmas) - 1, evaluations, perf_counter() - began)


def complete(p: Problem, partial: Sequence[int], count: int) -> list[int]:
    """Дополняет набор жадно (каждый раз лучшей стороной) до `count` сторон."""
    chosen = list(partial)
    while len(chosen) < count:
        variances = p.candidate_variances(chosen)
        variances[chosen] = np.inf
        chosen.append(int(variances.argmin()))
    return chosen


def default_strategies() -> dict[str, SelectionStrategy]:
    return {"swap": GreedySwapStrategy(), "annealing": SimulatedAnnealingStrategy(), "genetic": GeneticStrategy()}


def reference_solution(
    p: Problem, count: int, strategies: Mapping[str, str | SelectionStrategy],
) -> tuple[float, list[int], str]:
    """Эталонный минимум: точный перебор, если сочетаний немного, иначе лучшее из эвристик."""
    try:
        chosen = ExhaustiveStrategy().select(p, count).chosen
        return p.sigma(chosen), sorted(chosen), "точный перебор"
    except ValueError:
        pass
    best: tuple[float, list[int], str] | None = None
    for label, item in strategies.items():
        started = perf_counter()
        chosen = resolve_strategy(item).select(p, count).chosen
        sigma = p.sigma(chosen)
        logger.info("Эталон, {} сторон: {} дал {:.5f} м за {:.1f} с", count, label, sigma, perf_counter() - started)
        if best is None or sigma < best[0]:
            best = (sigma, sorted(chosen), f"лучшее из эвристик: {label}")
    if best is None:
        raise ValueError("Нужен точный перебор или хотя бы одна стратегия для эталона")
    return best


def refine_on_problem(
    p: Problem, experts: Sequence[Expert], counts: Sequence[int] = COUNTS,
    strategies: Mapping[str, str | SelectionStrategy] | None = None, repair: bool = True,
    random_starts: int = 10, seed: int = 0, max_iterations: int = 1000, steepest: bool = False,
) -> list[RefinementReport]:
    """Берёт решения экспертов как начальное приближение, спускается к локальному минимуму и сравнивает с эталоном.

    Стороны эксперта, которых нет среди допустимых кандидатов (зоны, длина, уже измеренные), при `repair=True`
    заменяются жадным дополнением, иначе эксперт пропускается. Для сравнения запускается `random_starts` спусков
    из случайных наборов. Ход расчёта пишется в лог.
    """
    strategies = strategies or default_strategies()
    index = {side: i for i, side in enumerate(p.sides)}
    reports = []
    for count in counts:
        given = [e for e in experts if e.gave(count)]
        if not given:
            continue
        try:
            p.check_count(count)
        except ValueError as error:
            reports.append(RefinementReport(count, None, "", [], [], [], 0, str(error)))
            continue
        logger.info("Вариант на {} сторон: экспертов {}, поиск эталона", count, len(given))
        reference, reference_sides, kind = reference_solution(p, count, strategies)

        starts, descents = [], []
        for number, e in enumerate(given, start=1):
            valid = list(dict.fromkeys(index[tuple(sorted(s))] for s in e.sides[count] if tuple(sorted(s)) in index))
            replaced = count - len(valid)
            if replaced and not repair:
                continue
            start = complete(p, valid, count) if replaced else valid
            starts.append((e, start, replaced))
            descents.append(descend(p, start, max_iterations, steepest))
            logger.info(
                "  {} сторон, эксперт {}/{} ({}): {:.5f} → {:.5f} м за {} итераций, {:.1f} с",
                count, number, len(given), e.name, descents[-1].sigmas[0], descents[-1].sigmas[-1],
                descents[-1].iterations, descents[-1].seconds,
            )
        rng = np.random.default_rng(seed + count)
        randoms = []
        for number in range(1, random_starts + 1):
            randoms.append(descend(p, rng.choice(len(p.sides), count, replace=False).tolist(), max_iterations, steepest))
            logger.info("  {} сторон, случайный старт {}/{}: {} итераций, {:.1f} с", count, number, random_starts, randoms[-1].iterations, randoms[-1].seconds)

        best_found = min((d.sigmas[-1] for d in [*descents, *randoms]), default=reference)
        if best_found < reference * (1 - RTOL):
            reference, kind = best_found, f"{kind}, улучшено спуском"
            winner = min([*descents, *randoms], key=lambda d: d.sigmas[-1])
            reference_sides = sorted(winner.final)
        runs = [
            Refinement(
                e, count, d.sigmas[0], d.sigmas[-1], d.iterations, d.evaluations, d.seconds,
                d.sigmas[-1] <= reference * (1 + RTOL), d.sigmas[-1] / reference - 1, replaced,
                len(set(d.final) - set(start)), d.sigmas, sorted(p.sides[c] for c in d.final),
            )
            for (e, start, replaced), d in zip(starts, descents)
        ]
        reports.append(RefinementReport(
            count, reference, kind, [p.sides[c] for c in reference_sides],
            sorted(runs, key=lambda r: (r.iterations, r.expert.file)),
            [d.iterations for d in randoms], sum(d.sigmas[-1] <= reference * (1 + RTOL) for d in randoms),
        ))
    return reports


def refine_experts(
    net: Network, observations: list[Observation], accuracy: Accuracy, experts: Sequence[Expert], **kwargs,
) -> list[RefinementReport]:
    """То же, что `refine_on_problem`, для сети с ограничениями (допустимые стороны берутся из `net`)."""
    return refine_on_problem(build_problem(net, observations, accuracy), experts, **kwargs)


def format_refinement(report: RefinementReport) -> list[str]:
    """Строки для вывода результатов по одному числу сторон."""
    if report.reference_sigma is None:
        return [f"Вариант на {report.count} сторон: оптимизация невозможна: {report.note}"]
    lines = [f"Вариант на {report.count} сторон: эталонный минимум {report.reference_sigma:.4f} м ({report.reference_kind})"]
    if report.random_iterations:
        mean = sum(report.random_iterations) / len(report.random_iterations)
        lines.append(
            f"  случайный старт: сошлись {report.random_converged} из {len(report.random_iterations)}, "
            f"в среднем {mean:.1f} итераций (от {min(report.random_iterations)} до {max(report.random_iterations)})"
        )
    lines.append(f"  {'Эксперт':<26}{'Статус':<10}{'СКП старт':>10}{'СКП итог':>10}{'итераций':>10}{'изменено':>10}{'к эталону':>11}  Итог")
    for r in report.runs:
        verdict = "сошёлся к минимуму" if r.converged else "застрял в локальном минимуме"
        if r.replaced:
            verdict += f"; заменено при ремонте: {r.replaced}"
        lines.append(
            f"  {r.expert.name:<26}{r.expert.status:<10}{r.start_sigma:>10.4f}{r.final_sigma:>10.4f}{r.iterations:>10}"
            f"{r.changed:>10}{r.excess:>+11.2%}  {verdict}"
        )
    return lines


def format_refinement_summary(reports: Sequence[RefinementReport]) -> list[str]:
    """Сводка по статусам: доля сошедшихся к минимуму и среднее число итераций; для сравнения — случайные старты."""
    lines = []
    for report in reports:
        if not report.runs:
            continue
        by_status: dict[str, list[Refinement]] = defaultdict(list)
        for run in report.runs:
            by_status[run.expert.status].append(run)
        cells = [
            f"{status}: сошлись {sum(r.converged for r in by_status[status])} из {len(by_status[status])}, "
            f"итераций в среднем {sum(r.iterations for r in by_status[status]) / len(by_status[status]):.1f}"
            for status in STATUSES if status in by_status
        ]
        total = sum(r.converged for r in report.runs)
        lines.append(f"{report.count} сторон: всего сошлись {total} из {len(report.runs)}; " + "; ".join(cells))
    return lines


def refinement_rows(reports: Sequence[RefinementReport]) -> list[dict]:
    """Строки для CSV: по одной на эксперта и вариант."""
    return [
        {
            "вариант": report.count, "файл": r.expert.file, "эксперт": r.expert.name, "статус": r.expert.status,
            "специальность": r.expert.specialty, "СКП старт, м": round(r.start_sigma, 6), "СКП итог, м": round(r.final_sigma, 6),
            "эталон, м": round(report.reference_sigma, 6), "к эталону": round(r.excess, 6), "итераций": r.iterations,
            "оценок вариантов": r.evaluations, "время, с": round(r.seconds, 3), "изменено сторон": r.changed,
            "заменено при ремонте": r.replaced, "сошёлся": r.converged,
        }
        for report in reports if report.reference_sigma is not None for r in report.runs
    ]


def write_refinement_csv(path: str | Path, reports: Sequence[RefinementReport]) -> Path:
    """Сохраняет результаты в CSV (UTF-8 с BOM, разделитель «;» — открывается в Excel)."""
    rows = refinement_rows(reports)
    path = Path(path)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["вариант"], delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return path
