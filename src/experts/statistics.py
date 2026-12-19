from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from .model import COUNTS, STATUSES, Expert, Side


@dataclass(frozen=True)
class ExpertStats:
    """Общая статистика по экспертам: состав, заполнение вариантов, популярные стороны и согласованность."""
    total: int
    by_status: dict[str, int]
    by_specialty: dict[str, int]
    gave: dict[int, dict[str, int]]
    popular: dict[int, list[tuple[Side, int]]]
    unique_sides: dict[int, int]
    agreement: dict[int, float | None]


def _jaccard(a: set[Side], b: set[Side]) -> float:
    return len(a & b) / len(a | b)


def summarize(experts: list[Expert], top: int = 10) -> ExpertStats:
    """Число экспертов по статусам и специальностям; сколько дали каждый вариант; частота сторон; средний коэффициент Жаккара."""
    by_status = {status: sum(e.status == status for e in experts) for status in STATUSES}
    gave = {c: {s: sum(e.status == s and e.gave(c) for e in experts) for s in STATUSES} for c in COUNTS}
    popular, unique, agreement = {}, {}, {}
    for count in COUNTS:
        given = [set(e.sides[count]) for e in experts if e.gave(count)]
        votes = Counter(side for chosen in given for side in chosen)
        popular[count] = sorted(votes.items(), key=lambda item: (-item[1], item[0]))[:top]
        unique[count] = len(votes)
        pairs = list(combinations(given, 2))
        agreement[count] = sum(_jaccard(a, b) for a, b in pairs) / len(pairs) if pairs else None
    return ExpertStats(
        len(experts), by_status, dict(Counter(e.specialty for e in experts).most_common()), gave, popular, unique, agreement,
    )


def format_stats(stats: ExpertStats) -> list[str]:
    """Строки для вывода общей статистики."""
    lines = [
        "Экспертов: " + f"{stats.total} (" + ", ".join(f"{status} — {n}" for status, n in stats.by_status.items()) + ")",
        "Специальности: " + "; ".join(f"{name} — {n}" for name, n in stats.by_specialty.items()),
    ]
    for count in COUNTS:
        agreement = stats.agreement[count]
        lines.append(
            f"Вариант на {count} сторон: дали {sum(stats.gave[count].values())} из {stats.total} "
            f"({', '.join(f'{status} {n}' for status, n in stats.gave[count].items())}); "
            f"различных сторон {stats.unique_sides[count]}; "
            f"согласованность (коэффициент Жаккара) {'—' if agreement is None else f'{agreement:.2f}'}"
        )
        if stats.popular[count]:
            lines.append("  чаще всего выбирали: " + ", ".join(f"{a}-{b} ({n})" for (a, b), n in stats.popular[count]))
    return lines
