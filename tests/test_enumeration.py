import io
from itertools import combinations
from math import comb

import numpy as np
import pytest

from src.optimization.enumeration import (
    EnumerationResult, Progress, _prefix_length, enumerate_combinations, format_enumeration,
)
from src.optimization.problem import Problem


def synthetic(points=30, candidates=14, seed=0) -> Problem:
    rng = np.random.default_rng(seed)
    n = 2 * points
    A = rng.normal(size=(3 * n, n))
    G = rng.normal(size=(candidates, n)) * (rng.random((candidates, n)) < 0.2)
    G[~G.any(axis=1), 0] = 1.0
    return Problem([(i, i + 1) for i in range(candidates)], G, np.linalg.inv(A.T @ A) * 50, 100.0)


def brute(p, k):
    return sorted((p.sigma(c), c) for c in combinations(range(len(p.sides)), k))


SPLIT = dict(single_task_limit=100, min_tasks=5, progress=False)


def test_prefix_length_rule():
    assert _prefix_length(14, 4, 2_000_000, 2_000) == 0
    assert _prefix_length(300, 5, 2_000_000, 2_000) == 2
    assert _prefix_length(14, 4, 100, 5) == 1
    assert _prefix_length(10, 3, 1, 10_000) == 2


@pytest.mark.parametrize("options", [dict(), SPLIT])
def test_matches_brute_force_single_process(options):
    p = synthetic()
    ordered = brute(p, 4)
    thresholds = {"лучший": ordered[0][0], "средний": ordered[500][0], "чуть хуже лучшего": ordered[0][0] + 1e-6, "худший+": ordered[-1][0] + 1e-3}
    result = enumerate_combinations(p, 4, thresholds, workers=1, top=3, progress=False, **{k: v for k, v in options.items() if k != "progress"})
    assert result.complete and result.processed == result.total == comb(14, 4) == 1001
    assert [round(s, 9) for s, _ in result.best] == [round(s, 9) for s, _ in ordered[:3]]
    assert result.best[0][1] == sorted(ordered[0][1])
    sigmas = np.array([s for s, _ in ordered])
    for label, value in thresholds.items():
        assert result.better[label] == int((sigmas < value - 1e-9).sum())
    assert result.better["лучший"] == 0 and result.place("лучший") == 1 and result.better["худший+"] == 1001
    assert result.histogram.sum() == 1001 and result.share_better("худший+") == 1.0


def test_count_better_bounds_contain_exact_value():
    p = synthetic()
    ordered = brute(p, 3)
    sigmas = np.array([s for s, _ in ordered])
    result = enumerate_combinations(p, 3, workers=1, progress=False, bins=200)
    for q in (0.05, 0.3, 0.5, 0.9):
        value = float(np.quantile(sigmas, q))
        low, high = result.count_better(value)
        assert low <= int((sigmas < value).sum()) <= high
    assert result.count_better(0.0) == (0, 0) and result.count_better(1e9) == (result.processed, result.processed)


def test_parallel_matches_serial():
    p = synthetic()
    thresholds = {"порог": brute(p, 4)[100][0]}
    serial = enumerate_combinations(p, 4, thresholds, workers=1, **SPLIT)
    parallel = enumerate_combinations(p, 4, thresholds, workers=2, **SPLIT)
    assert parallel.workers == 2 and parallel.complete
    assert parallel.better == serial.better and parallel.processed == serial.processed
    assert np.array_equal(parallel.histogram, serial.histogram)
    assert [round(s, 9) for s, _ in parallel.best] == [round(s, 9) for s, _ in serial.best]


def test_stop_and_resume_with_checkpoint(tmp_path):
    p = synthetic()
    thresholds = {"порог": brute(p, 4)[100][0]}
    path = tmp_path / "enum.pkl"
    full = enumerate_combinations(p, 4, thresholds, workers=1, **SPLIT)

    calls = {"n": 0}

    def stop_after_three():
        calls["n"] += 1
        return calls["n"] > 3

    partial = enumerate_combinations(p, 4, thresholds, workers=1, checkpoint=path, should_stop=stop_after_three, **SPLIT)
    assert not partial.complete and 0 < partial.processed < partial.total and path.exists()
    resumed = enumerate_combinations(p, 4, thresholds, workers=1, checkpoint=path, **SPLIT)
    assert resumed.complete and resumed.processed == full.processed == full.total
    assert resumed.better == full.better and np.array_equal(resumed.histogram, full.histogram)
    assert [round(s, 9) for s, _ in resumed.best] == [round(s, 9) for s, _ in full.best]
    again = enumerate_combinations(p, 4, thresholds, workers=1, checkpoint=path, **SPLIT)
    assert again.complete and again.better == full.better


def test_checkpoint_rejects_other_problem_or_thresholds(tmp_path):
    path = tmp_path / "enum.pkl"
    p = synthetic()
    enumerate_combinations(p, 3, {"a": 0.5}, workers=1, checkpoint=path, progress=False)
    with pytest.raises(ValueError, match="другой задаче"):
        enumerate_combinations(p, 3, {"a": 0.6}, workers=1, checkpoint=path, progress=False)
    with pytest.raises(ValueError, match="другой задаче"):
        enumerate_combinations(p, 4, {"a": 0.5}, workers=1, checkpoint=path, progress=False)
    with pytest.raises(ValueError, match="другой задаче"):
        enumerate_combinations(synthetic(seed=1), 3, {"a": 0.5}, workers=1, checkpoint=path, progress=False)


def test_progress_bar_output_and_format():
    p = synthetic()
    stream = io.StringIO()
    result = enumerate_combinations(p, 3, {"порог": 0.5}, workers=1, stream=stream, **{**SPLIT, "progress": True})
    text = stream.getvalue()
    assert "100.00%" in text and "лучшая СКП" in text and text.endswith("\n") and "█" in text
    lines = format_enumeration(result, p)
    assert lines[0].startswith("Перебор 3 сторон: просмотрено 364 из 364 (100.0%)")
    assert lines[1] == "Лучшие варианты:" and lines[2].startswith("   1. ") and any(line.startswith("  порог") for line in lines)
    partial = EnumerationResult(**{**result.__dict__, "complete": False, "processed": 100})
    assert "перебор не завершён" in format_enumeration(partial, p)[1]


def test_progress_line_and_duration():
    bar = Progress(1000, io.StringIO(), width=10)
    assert "50.00%" in bar.line(500, 500, 0.1)
    assert Progress.duration(59) == "59 с" and Progress.duration(125) == "2 мин 5 с"
    assert Progress.duration(3 * 3600 + 120) == "3 ч 2 мин" and Progress.duration(4 * 86400 + 7 * 3600) == "4 д 7 ч"


def test_more_sides_than_candidates_is_an_error():
    with pytest.raises(ValueError):
        enumerate_combinations(synthetic(candidates=5), 6, workers=1, progress=False)
