import csv
from itertools import permutations

import numpy as np
import pytest

from src.experts import Expert
from src.experts.similarity import (
    format_similarity, min_assignment, overall_pairs, pair_similarities, spatial_shift, write_similarity_csv,
)

# Ход вдоль оси «восток»: пункт i в точке (100·i, 0), сторона (i, i+1) — между ними
PTS = np.array([(100.0 * i, 0.0) for i in range(41)])


def expert(file, side_numbers, count=3, status="инженер"):
    return Expert(file, f"Эксперт {file}", "М", status, "", {count: tuple((i, i + 1) for i in side_numbers)})


def sigma_table(table):
    return lambda e, count: table[e.file]


def test_min_assignment_matches_brute_force():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 5, 6):
        cost = rng.random((n, n)).tolist()
        total, columns = min_assignment(cost)
        brute = min(sum(cost[i][p[i]] for i in range(n)) for p in permutations(range(n)))
        assert total == pytest.approx(brute) and sorted(columns) == list(range(n))


def test_spatial_shift_is_not_literal():
    a = [(0, 1), (10, 11), (20, 21)]
    b = [(1, 2), (11, 12), (21, 22)]  # ни одной общей стороны, но каждая сторона сдвинута на 100 м
    mean, worst = spatial_shift(PTS, a, b)
    assert mean == pytest.approx(100.0) and worst == pytest.approx(100.0)
    assert spatial_shift(PTS, a, a) == (0.0, 0.0)
    far = [(30, 31), (35, 36), (38, 39)]
    assert spatial_shift(PTS, a, far)[0] > 1000
    assert spatial_shift(PTS, a, b) == spatial_shift(PTS, b, a)
    assert spatial_shift(PTS, [], []) == (0.0, 0.0)
    with pytest.raises(ValueError):
        spatial_shift(PTS, a, b[:2])


def test_matching_ignores_order_of_sides():
    a = [(0, 1), (10, 11), (20, 21)]
    assert spatial_shift(PTS, a, [(20, 21), (0, 1), (10, 11)]) == (0.0, 0.0)
    reordered = [(2, 3), (22, 23), (12, 13)]
    mean, _ = spatial_shift(PTS, a, reordered)
    assert mean == pytest.approx(200.0)


def test_nearby_but_different_solutions_are_the_most_similar_pair():
    experts = [expert("a", [0, 10, 20]), expert("b", [1, 11, 21]), expert("c", [8, 18, 28])]
    table = {"a": 0.100, "b": 0.101, "c": 0.100}
    similarities = pair_similarities(PTS, experts, sigma_table(table), counts=(3,), length_scale=100.0, quality_scale=0.05)
    pairs = similarities[3]
    assert [(p.first.file, p.second.file) for p in pairs][0] == ("a", "b")
    assert pairs[0].common == 0 and pairs[0].shift == pytest.approx(100.0)
    assert pairs[0].distance < pairs[1].distance < pairs[2].distance
    assert pairs[0].quality_gap == pytest.approx(0.001 / 0.1005)


def test_quality_difference_changes_the_ranking():
    experts = [expert("a", [0, 10, 20]), expert("b", [1, 11, 21]), expert("c", [2, 12, 22])]
    close_quality = pair_similarities(PTS, experts, sigma_table({"a": 0.10, "b": 0.10, "c": 0.10}), counts=(3,), length_scale=100.0)[3]
    assert (close_quality[0].first.file, close_quality[0].second.file) in {("a", "b"), ("b", "c")}
    skewed = pair_similarities(PTS, experts, sigma_table({"a": 0.10, "b": 0.20, "c": 0.10}), counts=(3,), length_scale=100.0)[3]
    assert (skewed[0].first.file, skewed[0].second.file) == ("a", "c")
    twin = pair_similarities(PTS, [expert("x", [0, 10, 20]), expert("y", [0, 10, 20])], sigma_table({"x": 0.1, "y": 0.1}), counts=(3,))[3]
    assert twin[0].distance == 0 and twin[0].common == 3


def test_overall_pairs_average_over_shared_variants():
    a = Expert("a", "Эксперт a", "М", "студент", "", {3: ((0, 1), (10, 11), (20, 21)), 4: ((0, 1), (10, 11), (20, 21), (30, 31))})
    b = Expert("b", "Эксперт b", "М", "студент", "", {3: ((1, 2), (11, 12), (21, 22)), 4: ((3, 4), (13, 14), (23, 24), (33, 34))})
    c = Expert("c", "Эксперт c", "М", "студент", "", {3: ((0, 1), (10, 11), (20, 21))})
    sigma = lambda e, count: 0.1
    similarities = pair_similarities(PTS, [a, b, c], sigma, counts=(3, 4), length_scale=100.0)
    assert {(p.first.file, p.second.file) for p in similarities[4]} == {("a", "b")}
    rows = overall_pairs(similarities)
    by_pair = {(r.first.file, r.second.file): r for r in rows}
    assert set(by_pair) == {("a", "b"), ("a", "c"), ("b", "c")}
    assert by_pair[("a", "b")].counts == [3, 4] and by_pair[("a", "b")].shift == pytest.approx((100 + 300) / 2)
    assert by_pair[("a", "c")].distance == 0 and rows[0].first.file == "a" and rows[0].second.file == "c"
    assert [r.distance for r in rows] == sorted(r.distance for r in rows)


def test_counts_with_a_single_expert_are_skipped():
    assert pair_similarities(PTS, [expert("a", [0, 10, 20])], lambda e, c: 0.1, counts=(3, 5)) == {}


def test_formatting_and_csv(tmp_path):
    experts = [expert("a", [0, 10, 20]), expert("b", [1, 11, 21]), expert("c", [8, 18, 28])]
    similarities = pair_similarities(PTS, experts, sigma_table({"a": 0.1, "b": 0.1, "c": 0.11}), counts=(3,), length_scale=100.0)
    lines = format_similarity(similarities, overall_pairs(similarities), top=2)
    assert lines[0] == "Вариант на 3 сторон: самые похожие решения"
    assert "Эксперт a — Эксперт b" in lines[1] and "сдвиг сторон 100 м" in lines[1] and "буквально общих сторон 0 из 3" in lines[1]
    assert sum(line.startswith("  ") for line in lines) == 4 and "Сводно по всем вариантам:" in lines
    path = write_similarity_csv(tmp_path / "sim.csv", similarities)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert len(rows) == 3 and rows[0]["эксперт 1"] == "Эксперт a" and rows[0]["сдвиг сторон, м"] == "100.0"
    assert write_similarity_csv(tmp_path / "empty.csv", {}).read_text(encoding="utf-8-sig").strip() == "вариант"
