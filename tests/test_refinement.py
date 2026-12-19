import csv
from itertools import combinations

import numpy as np
import pytest

from src.experts import Expert, refine_experts
from src.experts.refinement import (
    complete, descend, format_refinement, format_refinement_summary, reference_solution, refine_on_problem,
    refinement_rows, write_refinement_csv,
)
from src.optimization import ExhaustiveStrategy, GreedySwapStrategy, select_azimuth_sides
from src.optimization.problem import Problem
from src.optimization.update import candidate_variances, posterior
from src.precision import azimuth_scheme, polyline_scheme


def synthetic(points=40, candidates=20, seed=0) -> Problem:
    rng = np.random.default_rng(seed)
    n = 2 * points
    A = rng.normal(size=(3 * n, n))
    G = rng.normal(size=(candidates, n)) * (rng.random((candidates, n)) < 0.15)
    G[~G.any(axis=1), 0] = 1.0
    return Problem([(i, i + 1) for i in range(candidates)], G, np.linalg.inv(A.T @ A) * 50, 100.0)


def sides(p, idx):
    return tuple(p.sides[c] for c in idx)


def expert(name, status, side_list, count=3):
    return Expert(name, f"Эксперт {name}", "Маркшейдерское дело", status, "", {count: tuple(side_list)})


STRATEGIES = {"swap": GreedySwapStrategy()}


def no_improving_swap(p, chosen):
    base = p.variance(chosen)
    for pos in range(len(chosen)):
        for c in range(len(p.sides)):
            if c not in chosen and p.variance(chosen[:pos] + [c] + chosen[pos + 1 :]) < base * (1 - 1e-9):
                return False
    return True


@pytest.mark.parametrize("chosen", [[], [3], [0, 5, 9], [2, 4, 6, 8, 10, 12]])
def test_fast_candidate_variances_match_the_general_formula(chosen):
    p = synthetic()
    expected = candidate_variances(posterior(p.Q0, p.G, p.w, chosen), p.G, p.w)
    assert p.candidate_variances(chosen) == pytest.approx(expected, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("steepest", [False, True])
def test_descent_reaches_a_local_minimum_with_decreasing_sigma(steepest):
    p = synthetic()
    start = [0, 1, 2]
    result = descend(p, start, steepest=steepest)
    assert result.sigmas[0] == pytest.approx(p.sigma(start)) and result.sigmas[-1] == pytest.approx(p.sigma(result.final))
    assert result.iterations == len(result.sigmas) - 1 and result.evaluations > 0
    assert all(a > b for a, b in zip(result.sigmas, result.sigmas[1:]))
    assert no_improving_swap(p, result.final) and len(set(result.final)) == 3


@pytest.mark.parametrize("steepest", [False, True])
def test_descent_from_optimum_makes_no_iterations(steepest):
    p = synthetic()
    best = ExhaustiveStrategy().select(p, 3).chosen
    result = descend(p, best, steepest=steepest)
    assert result.iterations == 0 and sorted(result.final) == sorted(best)
    assert descend(p, [0, 1, 2], max_iterations=1, steepest=steepest).iterations <= 1


def test_sweep_needs_far_fewer_evaluations_than_steepest():
    p = synthetic(points=60, candidates=40)
    start = list(range(8))
    sweep, steep = descend(p, start), descend(p, start, steepest=True)
    assert sweep.evaluations < steep.evaluations
    assert no_improving_swap(p, sweep.final) and no_improving_swap(p, steep.final)


def test_complete_extends_greedily():
    p = synthetic()
    filled = complete(p, [4], 3)
    assert filled[0] == 4 and len(set(filled)) == 3
    assert complete(p, [1, 2, 3], 3) == [1, 2, 3]


def test_reference_is_exact_when_possible():
    p = synthetic()
    sigma, chosen, kind = reference_solution(p, 3, STRATEGIES)
    assert kind == "точный перебор" and sigma == pytest.approx(min(p.sigma(c) for c in combinations(range(20), 3)))
    assert p.sigma(chosen) == pytest.approx(sigma)


@pytest.mark.parametrize("steepest", [False, True])
def test_refinement_of_expert_solutions(steepest):
    p = synthetic()
    best = ExhaustiveStrategy().select(p, 3).chosen
    poor = [0, 1, 2]
    experts = [expert("a", "студент", sides(p, poor)), expert("b", "инженер", sides(p, best))]
    (report,) = refine_on_problem(p, experts, counts=(3,), strategies=STRATEGIES, random_starts=6, steepest=steepest)
    by_file = {r.expert.file: r for r in report.runs}
    assert report.count == 3 and report.reference_kind == "точный перебор" and len(report.reference_sides) == 3
    optimal = by_file["b"]
    assert optimal.iterations == 0 and optimal.converged and optimal.excess == pytest.approx(0.0, abs=1e-9)
    start = by_file["a"]
    assert start.final_sigma <= start.start_sigma and start.iterations >= 1 and start.replaced == 0
    assert start.sigmas[0] == pytest.approx(p.sigma(poor)) and start.changed >= 1
    assert start.converged == (start.excess <= 1e-6)
    assert [r.iterations for r in report.runs] == sorted(r.iterations for r in report.runs)
    assert len(report.random_iterations) == 6 and 0 <= report.random_converged <= 6


def test_unavailable_sides_are_repaired_or_skipped():
    p = synthetic()
    foreign = [(100, 101), *sides(p, [3, 4])]
    experts = [expert("a", "студент", foreign)]
    (repaired,) = refine_on_problem(p, experts, counts=(3,), strategies=STRATEGIES, random_starts=0)
    assert repaired.runs[0].replaced == 1 and repaired.random_iterations == []
    skipped = refine_on_problem(p, experts, counts=(3,), strategies=STRATEGIES, repair=False, random_starts=0)
    assert skipped[0].runs == []


def test_count_larger_than_candidates_and_missing_variants():
    p = synthetic(candidates=5)
    experts = [expert("a", "студент", sides(p, [0, 1, 2, 3, 4, 0]), count=6), expert("b", "инженер", sides(p, [0, 1]), count=2)]
    reports = refine_on_problem(p, experts, counts=(6, 10, 2), strategies=STRATEGIES, random_starts=0)
    assert [r.count for r in reports] == [6, 2]
    assert reports[0].reference_sigma is None and "допустимых кандидатов" in reports[0].note and reports[0].runs == []
    assert any("оптимизация невозможна" in line for line in format_refinement(reports[0]))
    assert reports[1].runs[0].converged


def test_report_formatting_rows_and_csv(tmp_path):
    p = synthetic()
    experts = [expert("a", "студент", sides(p, [0, 1, 2])), expert("b", "инженер", sides(p, [5, 6, 7]))]
    reports = refine_on_problem(p, experts, counts=(3,), strategies=STRATEGIES, random_starts=4)
    lines = format_refinement(reports[0])
    assert lines[0].startswith("Вариант на 3 сторон: эталонный минимум") and "случайный старт: сошлись" in lines[1]
    assert len(lines) == 5 and all(("сошёлся к минимуму" in line or "застрял" in line) for line in lines[3:])
    summary = format_refinement_summary(reports)
    assert summary[0].startswith("3 сторон: всего сошлись") and "студент:" in summary[0] and "инженер:" in summary[0]
    rows = refinement_rows(reports)
    assert len(rows) == 2 and {r["файл"] for r in rows} == {"a", "b"} and all("итераций" in r for r in rows)
    path = write_refinement_csv(tmp_path / "refine.csv", reports)
    with path.open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f, delimiter=";"))) == 2
    assert write_refinement_csv(tmp_path / "empty.csv", []).read_text(encoding="utf-8-sig").strip() == "вариант"


def test_refine_experts_on_chain_pairs(chain, accuracy):
    pair_experts = [expert(f"p{i}", "студент", pair, count=2) for i, pair in enumerate(combinations(chain.edges(), 2))]
    (report,) = refine_experts(
        chain, polyline_scheme(chain), accuracy, pair_experts, counts=(2,), strategies={"swap": "swap"}, random_starts=3,
    )
    optimal = select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 2, "exhaustive")
    assert report.reference_kind == "точный перебор" and report.reference_sigma == pytest.approx(optimal.max_sigma)
    assert len(report.runs) == 6 and all(r.final_sigma <= r.start_sigma + 1e-12 for r in report.runs)
    assert any(r.converged for r in report.runs)
    assert all(r.excess == pytest.approx(0.0, abs=1e-5) for r in report.runs if r.converged)
    assert all(r.replaced == 0 for r in report.runs)


def test_refine_experts_repairs_measured_sides(chain, accuracy):
    chain.add_azimuth(0, 2)
    observations = polyline_scheme(chain) + azimuth_scheme(chain)
    experts = [expert("a", "инженер", [(0, 2), (2, 3)], count=2)]
    (report,) = refine_experts(chain, observations, accuracy, experts, counts=(2,), strategies={"swap": "swap"}, random_starts=0)
    assert report.runs[0].replaced == 1
    assert (0, 2) not in report.runs[0].final_sides