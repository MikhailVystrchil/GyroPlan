import numpy as np
import pytest

from src.optimization import (
    ExhaustiveStrategy, GeneticStrategy, GreedyStrategy, GreedySwapStrategy, SimulatedAnnealingStrategy,
    WorstStrategy, compare_strategies, resolve_strategy, select_azimuth_sides, solve,
)
from src.optimization.problem import Problem
from src.optimization.strategies import STRATEGIES
from src.precision import polyline_scheme


def synthetic(points=40, candidates=30, seed=0) -> Problem:
    rng = np.random.default_rng(seed)
    n = 2 * points
    A = rng.normal(size=(3 * n, n))
    G = rng.normal(size=(candidates, n)) * (rng.random((candidates, n)) < 0.15)
    G[~G.any(axis=1), 0] = 1.0
    return Problem([(i, i + 1) for i in range(candidates)], G, np.linalg.inv(A.T @ A) * 50, 100.0)


FAST = {
    "greedy": GreedyStrategy(),
    "swap": GreedySwapStrategy(),
    "annealing": SimulatedAnnealingStrategy(iterations=3000),
    "genetic": GeneticStrategy(population=30, generations=40),
    "exhaustive": ExhaustiveStrategy(),
}


def test_registry_and_resolve():
    assert list(STRATEGIES) == ["greedy", "swap", "annealing", "genetic", "exhaustive"]
    assert isinstance(resolve_strategy("swap"), GreedySwapStrategy)
    strategy = SimulatedAnnealingStrategy(seed=5)
    assert resolve_strategy(strategy) is strategy
    with pytest.raises(ValueError, match="Неизвестная стратегия"):
        resolve_strategy("tabu")


@pytest.mark.parametrize("name", list(FAST))
def test_strategies_return_valid_sets(name):
    p = synthetic()
    result = FAST[name].select(p, 3)
    assert len(result.chosen) == len(set(result.chosen)) == 3 and all(0 <= c < len(p.sides) for c in result.chosen)
    assert result.trace and result.trace[-1].max_sigma == pytest.approx(p.sigma(result.chosen))
    sigmas = [step.max_sigma for step in result.trace]
    assert sigmas == sorted(sigmas, reverse=True)


def test_quality_ordering_on_small_problem():
    p = synthetic()
    exact = p.sigma(FAST["exhaustive"].select(p, 3).chosen)
    sigmas = {name: p.sigma(FAST[name].select(p, 3).chosen) for name in FAST}
    assert sigmas["swap"] <= sigmas["greedy"] + 1e-12
    assert all(value >= exact - 1e-12 for value in sigmas.values())
    assert sigmas["annealing"] <= exact * 1.05 and sigmas["genetic"] <= exact * 1.05


def test_stochastic_strategies_are_reproducible():
    p = synthetic()
    for make in (lambda s: SimulatedAnnealingStrategy(iterations=500, seed=s), lambda s: GeneticStrategy(population=20, generations=10, seed=s)):
        assert make(3).select(p, 4).chosen == make(3).select(p, 4).chosen


def test_warm_start_never_gets_worse():
    p = synthetic(60, 80, seed=2)
    greedy = GreedyStrategy().select(p, 6).chosen
    for strategy in (
        GreedySwapStrategy(start=SimulatedAnnealingStrategy(iterations=300, start=GreedyStrategy())),
        SimulatedAnnealingStrategy(iterations=500, start=GreedyStrategy()),
        GeneticStrategy(population=20, generations=10, warm_start=GreedyStrategy()),
    ):
        assert p.sigma(strategy.select(p, 6).chosen) <= p.sigma(greedy) + 1e-12


def test_all_candidates_and_empty_selection_are_handled():
    p = synthetic(candidates=5)
    for strategy in (SimulatedAnnealingStrategy(iterations=10), GeneticStrategy(population=4, generations=2)):
        assert sorted(strategy.select(p, 5).chosen) == [0, 1, 2, 3, 4]
        assert strategy.select(p, 0).chosen == []


def test_exhaustive_limit_is_a_parameter():
    with pytest.raises(ValueError):
        ExhaustiveStrategy(limit=3).select(synthetic(candidates=10), 2)


def test_worst_is_not_better_than_greedy():
    p = synthetic()
    assert p.sigma(WorstStrategy().select(p, 3).chosen) >= p.sigma(GreedyStrategy().select(p, 3).chosen)


@pytest.mark.parametrize("bad", [
    lambda: SimulatedAnnealingStrategy(iterations=0),
    lambda: SimulatedAnnealingStrategy(initial_temperature=0.001, final_temperature=0.01),
    lambda: GeneticStrategy(population=1),
    lambda: GeneticStrategy(elite=60),
    lambda: GeneticStrategy(mutation=1.5),
])
def test_invalid_parameters(bad):
    with pytest.raises(ValueError):
        bad()


def test_solve_accepts_names_and_instances():
    p = synthetic()
    assert solve(p, 3, "greedy").sides == solve(p, 3, GreedyStrategy()).sides
    with pytest.raises(ValueError):
        solve(p, 31)


@pytest.mark.parametrize("strategy", [SimulatedAnnealingStrategy(iterations=300), GeneticStrategy(population=20, generations=10)])
def test_new_strategies_on_real_scheme(chain, accuracy, strategy):
    exact = select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 2, "exhaustive")
    found = select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 2, strategy)
    assert found.sides == exact.sides and found.max_sigma == pytest.approx(exact.max_sigma)


def test_compare_strategies(chain, accuracy):
    runs = compare_strategies(
        chain, polyline_scheme(chain), accuracy, 2,
        {"swap": "swap", "sa": SimulatedAnnealingStrategy(iterations=300), "ga": GeneticStrategy(population=20, generations=10)},
    )
    assert [run.label for run in runs] == ["swap", "sa", "ga"]
    assert all(run.seconds >= 0 and len(run.selection.sides) == 2 for run in runs)
