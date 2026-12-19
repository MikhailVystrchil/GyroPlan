import numpy as np
import pytest

from src.experts import Evaluation, Expert, ExpertResult, OptimizerRun
from src.optimization import Distribution
from src.visualization.expert_distribution_plotly import LANE, plot_expert_distribution_plotly

POOL = np.sort(np.round(np.linspace(0.10, 0.30, 200), 5))


def result(file, status, sigma, rank, gap=None, better=None):
    expert = Expert(file, f"Эксперт {file}", "Маркшейдерское дело", status, "", {2: ()})
    return ExpertResult(expert, sigma, rank, gap, better, 2)


def evaluation(count=2, optimizer=True):
    experts = [result("a", "студент", 0.20, 3, 0.2, 0.5), result("b", "инженер", 0.12, 1, 0.0, 0.9), result("c", "инженер", 0.15, 2, 0.5, 0.75)]
    runs = [OptimizerRun("swap", 0.10, [], 0.1)] if optimizer else []
    return Evaluation(count, 0.3, sorted(experts, key=lambda r: r.sigma), runs)


def distribution(count=2, exact=True):
    return Distribution(count, len(POOL), exact, POOL, float(POOL[0]), 0.105)


def marker_traces(fig):
    return [t for t in fig.data if t.type == "scatter" and t.mode == "markers"]


def test_traces_and_positions():
    fig = plot_expert_distribution_plotly([evaluation()], {2: distribution()})
    bars = [t for t in fig.data if t.type == "bar"]
    assert len(bars) == 1 and np.isclose(bars[0].y.sum(), 100.0)
    markers = {(t.name, t.xaxis): t for t in marker_traces(fig)}
    assert set(markers) == {("студент", "x"), ("инженер", "x"), ("студент", "x2"), ("инженер", "x2")}
    strip = markers[("инженер", "x")]
    assert sorted(strip.x) == [0.12, 0.15] and all(y < 0 for y in strip.y)
    on_curve = markers[("инженер", "x2")]
    expected = [100 * np.searchsorted(POOL, s + 1e-12, side="right") / len(POOL) for s in on_curve.x]
    assert list(on_curve.y) == pytest.approx(expected)
    assert strip.y[0] == pytest.approx(-2 * LANE * bars[0].y.max())
    assert [t.name for t in fig.data if t.showlegend] == ["студент", "инженер"]
    assert "лучше 90% случайных расстановок" in markers[("инженер", "x")].text[0]


def test_reference_lines_and_layout():
    fig = plot_expert_distribution_plotly([evaluation()], {2: distribution()})
    assert [round(s.x0, 3) for s in fig.layout.shapes] == [0.10, 0.10]
    assert any("оптимизатор: swap 0.100 м" in (a.text or "") for a in fig.layout.annotations)
    assert fig.layout.yaxis2.type == "log" and fig.layout.yaxis.range[0] < 0
    without = plot_expert_distribution_plotly([evaluation(optimizer=False)], {2: distribution()})
    assert any("оптимум выборки" in (a.text or "") for a in without.layout.annotations)


def test_several_counts_and_missing_distribution():
    fig = plot_expert_distribution_plotly([evaluation(5), evaluation(10)], {5: distribution(5, exact=False), 10: None})
    titles = [a.text for a in fig.layout.annotations if "расстановок" in (a.text or "") and "сторон" in a.text]
    assert titles == [f"5 сторон: {len(POOL):,} расстановок (выборка {len(POOL):,})"]
    with pytest.raises(ValueError):
        plot_expert_distribution_plotly([evaluation(10)], {10: None})
    two = plot_expert_distribution_plotly([evaluation(5), evaluation(10)], {5: distribution(5), 10: distribution(10)})
    assert len([t for t in two.data if t.type == "bar"]) == 2 and two.layout.height == 880


def test_expert_better_than_all_random_is_drawn_at_the_floor():
    best = Evaluation(2, 0.3, [result("a", "студент", 0.05, 1, -0.5, 1.0)], [OptimizerRun("swap", 0.10, [], 0.1)])
    fig = plot_expert_distribution_plotly([best], {2: distribution()})
    curve = next(t for t in marker_traces(fig) if t.xaxis == "x2")
    assert curve.y[0] == pytest.approx(100 / len(POOL))
