import csv
from itertools import combinations

import numpy as np
import pytest

from src.experts import (
    Expert, NetworkBackend, OptimizerRun, evaluate, format_evaluation, format_summary, group_gaps, overall_ranking,
    ranking_rows, write_ranking_csv,
)
from src.optimization import Sampling, select_azimuth_sides
from src.precision import polyline_scheme

A = ((1, 2), (2, 3))
B = ((3, 4), (4, 5))
C = ((5, 6), (6, 7))


def expert(file, status, sides, count=2, specialty="Маркшейдерское дело"):
    return Expert(file, f"Эксперт {file}", specialty, status, "", {count: tuple(sides)})


class Fake:
    baseline = 0.3

    def __init__(self, sigmas, runs=(), pool=None, fail="", measured=()):
        self.sigmas, self.runs, self.pool, self.fail, self.measured = sigmas, list(runs), pool, fail, set(measured)

    def expert_sigma(self, sides):
        return self.sigmas[tuple(sorted(sides))], len([s for s in sides if s not in self.measured])

    def optimizers(self, count):
        if self.fail:
            raise ValueError(self.fail)
        return self.runs

    def random_sigmas(self, count):
        return self.pool


def fake(**kwargs):
    runs = [OptimizerRun("annealing", 0.11, [(9, 10)], 1.5), OptimizerRun("swap", 0.10, [(8, 9)], 0.1), OptimizerRun("greedy", 0.105, [], 0.0)]
    return Fake({A: 0.12, B: 0.10, C: 0.12}, kwargs.pop("runs", runs), **kwargs)


def experts():
    return [expert("a", "студент", A), expert("b", "инженер", B), expert("c", "инженер", C, specialty="Геодезия")]


def test_ranking_gap_and_random_comparison():
    pool = np.array([0.10, 0.11, 0.12, 0.13, 0.14])
    (evaluation,) = evaluate(experts(), fake(pool=pool), counts=(2,))
    assert [(r.expert.file, r.rank) for r in evaluation.experts] == [("b", 1), ("a", 2), ("c", 2)]
    assert [round(r.gap, 6) for r in evaluation.experts] == [0.0, 0.2, 0.2]
    assert [r.better_than_random for r in evaluation.experts] == pytest.approx([0.8, 0.4, 0.4])
    assert [run.label for run in evaluation.optimizers] == ["swap", "greedy", "annealing"]
    assert evaluation.best_optimizer.sigma == 0.10 and evaluation.count == 2 and evaluation.baseline == 0.3


def test_counts_without_experts_are_skipped():
    assert evaluate(experts(), fake(), counts=(5, 10)) == []
    assert [e.count for e in evaluate(experts(), fake(), counts=(5, 2))] == [2]


def test_optimizer_unavailable():
    (evaluation,) = evaluate(experts(), fake(fail="Нельзя выбрать 2 сторон: допустимых кандидатов 1"), counts=(2,))
    assert evaluation.optimizers == [] and "допустимых кандидатов 1" in evaluation.note
    assert all(r.gap is None and r.better_than_random is None for r in evaluation.experts)
    assert [r.rank for r in evaluation.experts] == [1, 2, 2]
    assert any("оптимизатор недоступен" in line for line in format_evaluation(evaluation))
    assert overall_ranking([evaluation]) == []


def test_expert_better_than_optimizer_is_marked():
    runs = [OptimizerRun("swap", 0.11, [], 0.1)]
    (evaluation,) = evaluate(experts(), fake(runs=runs), counts=(2,))
    assert evaluation.experts[0].gap == pytest.approx(0.10 / 0.11 - 1) and evaluation.experts[0].gap < 0
    assert "лучше оптимизатора" in format_evaluation(evaluation)[-3]


def test_new_sides_are_reported():
    (evaluation,) = evaluate(experts(), fake(measured=[(1, 2)]), counts=(2,))
    by_file = {r.expert.file: r for r in evaluation.experts}
    assert by_file["a"].new_sides == 1 and by_file["b"].new_sides == 2
    assert any("новых сторон 1" in line for line in format_evaluation(evaluation))


def test_group_and_overall_summaries():
    evaluations = evaluate(experts(), fake(), counts=(2,))
    by_status = group_gaps(evaluations, lambda e: e.status)
    assert by_status["студент"][2] == (pytest.approx(0.2), 1) and by_status["инженер"][2] == (pytest.approx(0.1), 2)
    assert list(group_gaps(evaluations, lambda e: e.specialty)) == ["Геодезия", "Маркшейдерское дело"]
    assert [(e.file, round(gap, 6), n) for e, gap, n in overall_ranking(evaluations)] == [("b", 0.0, 1), ("a", 0.2, 1), ("c", 0.2, 1)]
    lines = format_summary(evaluations)
    assert lines[0].startswith("Сводный рейтинг") and any("студент" in line and "+20.0%" in line for line in lines)


def test_overall_ranking_averages_variants():
    first = expert("a", "студент", A, count=2)
    second = Expert("a", "Эксперт a", "Маркшейдерское дело", "студент", "", {2: A, 3: B})
    ev2 = evaluate([second], Fake({A: 0.12, B: 0.12}, [OptimizerRun("swap", 0.10, [], 0.0)]), counts=(2, 3))
    assert len(ev2) == 2 and overall_ranking(ev2)[0][1:] == (pytest.approx(0.2), 2)
    assert first.gave(2)


def test_csv_and_rows(tmp_path):
    evaluations = evaluate(experts(), fake(pool=np.array([0.1, 0.2])), counts=(2,))
    rows = ranking_rows(evaluations)
    assert len(rows) == 3 and rows[0]["эксперт"] == "Эксперт b" and rows[0]["лучший оптимизатор"] == "swap"
    path = write_ranking_csv(tmp_path / "ranking.csv", evaluations)
    with path.open(encoding="utf-8-sig", newline="") as f:
        read = list(csv.DictReader(f, delimiter=";"))
    assert [r["место"] for r in read] == ["1", "2", "2"] and read[0]["СКП, м"] == "0.1"
    empty = write_ranking_csv(tmp_path / "empty.csv", [])
    assert empty.read_text(encoding="utf-8-sig").strip() == "вариант"


def test_format_evaluation_layout():
    (evaluation,) = evaluate(experts(), fake(), counts=(2,))
    lines = format_evaluation(evaluation)
    assert lines[0] == "Вариант на 2 сторон (без новых азимутов 0.3000 м)"
    assert sum("оптимизатор" in line for line in lines) == 3
    assert "Эксперт" in lines[4] and len(lines) == 8 and lines[5].lstrip().startswith("1 ") and "+0.0%" in lines[5]


def pair_experts(chain):
    """Эксперты на всех парах сторон цепочки: для каждой пары — отдельный «эксперт»."""
    return [expert(f"p{i}", "студент", pair) for i, pair in enumerate(combinations(chain.edges(), 2))]


def test_network_backend_ranks_pairs_and_matches_optimizer(chain, accuracy):
    backend = NetworkBackend(chain, accuracy, {"swap": "swap"}, Sampling(samples=1000))
    optimal = select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 2, "exhaustive")
    assert backend.baseline == pytest.approx(optimal.baseline_max_sigma)
    assert backend.expert_sigma(optimal.sides) == (pytest.approx(optimal.max_sigma), 2)

    (evaluation,) = evaluate(pair_experts(chain), backend, counts=(2,))
    sigmas = [r.sigma for r in evaluation.experts]
    assert sigmas == sorted(sigmas) and len(sigmas) == 6
    best, worst = evaluation.experts[0], evaluation.experts[-1]
    assert best.rank == 1 and best.gap == pytest.approx(0.0, abs=1e-9)
    assert worst.gap > 0 and worst.better_than_random == 0.0 and best.better_than_random > worst.better_than_random
    assert evaluation.best_optimizer.sigma == pytest.approx(optimal.max_sigma)


def test_network_backend_does_not_duplicate_measured_sides(chain, accuracy):
    chain.add_azimuth(0, 2)
    backend = NetworkBackend(chain, accuracy, {"swap": "swap"})
    with_measured, new = backend.expert_sigma([(0, 2), (2, 3)])
    only_new, _ = backend.expert_sigma([(2, 3)])
    assert new == 1 and with_measured == pytest.approx(only_new)
    assert backend.random_sigmas(2) is None


def test_too_many_sides_for_optimizer_is_reported(chain, accuracy):
    backend = NetworkBackend(chain, accuracy, {"swap": "swap"})
    experts = [Expert("a", "Эксперт a", "М", "студент", "", {5: ((0, 2), (2, 3), (3, 4), (1, 4))})]
    (evaluation,) = evaluate(experts, backend, counts=(5,))
    assert evaluation.optimizers == [] and "допустимых кандидатов" in evaluation.note
    assert evaluation.experts[0].gap is None and evaluation.experts[0].new_sides == 4


def test_distribution_is_cached_and_optional(chain, accuracy):
    with_sampling = NetworkBackend(chain, accuracy, {"swap": "swap"}, Sampling(samples=1000))
    first = with_sampling.distribution(2)
    assert first is with_sampling.distribution(2) and first.total == 6 and first.exact
    assert with_sampling.random_sigmas(2) is first.sigmas
    assert with_sampling.distribution(5) is None
    assert NetworkBackend(chain, accuracy, {"swap": "swap"}).distribution(2) is None
