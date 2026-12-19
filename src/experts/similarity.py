import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import hypot
from pathlib import Path

import numpy as np

from .density import default_bandwidth, side_midpoints
from .model import COUNTS, Expert, Side


@dataclass(frozen=True)
class PairSimilarity:
    """Сходство двух решений эксперта на одно число сторон: положение сторон, качество и объединённое расстояние."""
    count: int
    first: Expert
    second: Expert
    shift: float  # средний сдвиг сторон при наилучшем сопоставлении середин, м
    max_shift: float  # наибольший сдвиг в этом сопоставлении, м
    common: int  # сколько сторон совпадает буквально
    sigma_first: float
    sigma_second: float
    quality_gap: float  # |σ₁ − σ₂| относительно среднего
    distance: float  # объединённое расстояние: чем меньше, тем решения похожее


@dataclass(frozen=True)
class OverallPair:
    """Сводное сходство пары по всем вариантам, которые дали оба эксперта."""
    first: Expert
    second: Expert
    counts: list[int]
    shift: float
    quality_gap: float
    distance: float


def min_assignment(cost: Sequence[Sequence[float]]) -> tuple[float, list[int]]:
    """Задача о назначениях (венгерский алгоритм, O(n³)): наименьшая суммарная стоимость и столбец для каждой строки."""
    n = len(cost)
    inf = float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [inf] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    current = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if current < minv[j]:
                        minv[j], way[j] = current, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    columns = [0] * n
    for j in range(1, n + 1):
        columns[p[j] - 1] = j - 1
    return sum(cost[i][columns[i]] for i in range(n)), columns


def spatial_shift(pts: np.ndarray, first: Sequence[Side], second: Sequence[Side]) -> tuple[float, float]:
    """Пространственная близость наборов сторон: средний и наибольший сдвиг середин при наилучшем сопоставлении, м.

    Стороны не сравниваются буквально: каждой стороне первого набора ставится в соответствие сторона второго так,
    чтобы суммарное расстояние между серединами было наименьшим.
    """
    a, b = side_midpoints(pts, first), side_midpoints(pts, second)
    if len(a) != len(b):
        raise ValueError("Наборы сторон должны быть одного размера")
    if not len(a):
        return 0.0, 0.0
    distances = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    total, columns = min_assignment(distances.tolist())
    return total / len(a), float(max(distances[i, c] for i, c in enumerate(columns)))


def pair_similarities(
    pts: np.ndarray, experts: Sequence[Expert], sigma_of: Callable[[Expert, int], float],
    counts: Sequence[int] = COUNTS, length_scale: float | None = None, quality_scale: float = 0.05,
) -> dict[int, list[PairSimilarity]]:
    """Сходство всех пар экспертов по каждому варианту; пары упорядочены от самых похожих.

    Объединённое расстояние √((сдвиг/L)² + (разница качества/Q)²): `length_scale` L — сдвиг, который
    считается «заметным» (по умолчанию радиус близости 4 % размера сети), `quality_scale` Q — заметная относительная
    разница наибольшей СКП (по умолчанию 5 %). Равные решения дают 0.
    """
    length_scale = length_scale or default_bandwidth(pts)
    result: dict[int, list[PairSimilarity]] = {}
    for count in counts:
        given = [e for e in experts if e.gave(count)]
        sigmas = {e.file: sigma_of(e, count) for e in given}
        pairs = []
        for first, second in combinations(given, 2):
            shift, max_shift = spatial_shift(pts, first.sides[count], second.sides[count])
            s1, s2 = sigmas[first.file], sigmas[second.file]
            gap = abs(s1 - s2) / ((s1 + s2) / 2)
            common = len({tuple(sorted(s)) for s in first.sides[count]} & {tuple(sorted(s)) for s in second.sides[count]})
            pairs.append(PairSimilarity(
                count, first, second, shift, max_shift, common, s1, s2, gap,
                hypot(shift / length_scale, gap / quality_scale),
            ))
        if pairs:
            result[count] = sorted(pairs, key=lambda pair: (pair.distance, pair.first.file, pair.second.file))
    return result


def overall_pairs(similarities: dict[int, list[PairSimilarity]]) -> list[OverallPair]:
    """Сводное сходство: среднее объединённое расстояние пары по общим вариантам; от самых похожих пар."""
    grouped: dict[tuple[str, str], list[PairSimilarity]] = {}
    for pairs in similarities.values():
        for pair in pairs:
            grouped.setdefault((pair.first.file, pair.second.file), []).append(pair)
    rows = [
        OverallPair(
            items[0].first, items[0].second, sorted(p.count for p in items),
            sum(p.shift for p in items) / len(items), sum(p.quality_gap for p in items) / len(items),
            sum(p.distance for p in items) / len(items),
        )
        for items in grouped.values()
    ]
    return sorted(rows, key=lambda row: (row.distance, row.first.file, row.second.file))


def format_similarity(
    similarities: dict[int, list[PairSimilarity]], overall: Sequence[OverallPair] | None = None, top: int = 5,
) -> list[str]:
    """Строки для вывода: самые похожие пары по каждому варианту и в целом."""
    lines = []
    for count, pairs in similarities.items():
        lines.append(f"Вариант на {count} сторон: самые похожие решения")
        for place, p in enumerate(pairs[:top], start=1):
            lines.append(
                f"  {place:>2}. {p.first.name} — {p.second.name}: расстояние {p.distance:.2f}; сдвиг сторон {p.shift:.0f} м "
                f"(наибольший {p.max_shift:.0f} м), СКП {p.sigma_first:.4f} / {p.sigma_second:.4f} м (разница {p.quality_gap:.1%}), "
                f"буквально общих сторон {p.common} из {count}"
            )
    if overall:
        lines.append("Сводно по всем вариантам:")
        for place, o in enumerate(overall[:top], start=1):
            lines.append(
                f"  {place:>2}. {o.first.name} — {o.second.name}: расстояние {o.distance:.2f}; сдвиг {o.shift:.0f} м, "
                f"разница качества {o.quality_gap:.1%}, варианты: {', '.join(map(str, o.counts))}"
            )
    return lines


def similarity_rows(similarities: dict[int, list[PairSimilarity]]) -> list[dict]:
    """Строки для CSV: по одной на пару и вариант."""
    return [
        {
            "вариант": p.count, "эксперт 1": p.first.name, "эксперт 2": p.second.name, "статус 1": p.first.status,
            "статус 2": p.second.status, "сдвиг сторон, м": round(p.shift, 1), "наибольший сдвиг, м": round(p.max_shift, 1),
            "общих сторон": p.common, "СКП 1, м": round(p.sigma_first, 6), "СКП 2, м": round(p.sigma_second, 6),
            "разница качества": round(p.quality_gap, 6), "расстояние": round(p.distance, 4),
        }
        for pairs in similarities.values() for p in pairs
    ]


def write_similarity_csv(path: str | Path, similarities: dict[int, list[PairSimilarity]]) -> Path:
    """Сохраняет сходство всех пар в CSV (UTF-8 с BOM, разделитель «;» — открывается в Excel)."""
    rows = similarity_rows(similarities)
    path = Path(path)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["вариант"], delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return path