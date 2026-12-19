import numpy as np
import pytest

from src.experts import Expert, OverallPair, PairSimilarity, overall_pairs
from src.visualization.similarity_plotly import COLORS, classical_mds, cluster_order, plot_similarity_plotly


def expert(file, status="инженер", name=None):
    return Expert(file, name or f"Эксперт {file}", "Маркшейдерское дело", status, "", {5: ((1, 2),)})


def pair(a, b, count, distance, shift=100.0, gap=0.01, common=1):
    return PairSimilarity(count, a, b, shift, shift * 1.5, common, 0.1, 0.1 * (1 + gap), gap, distance)


def block_pairs(count, experts, near):
    """Расстояния: внутри блока близко, между блоками далеко."""
    items = []
    for i, a in enumerate(experts):
        for j in range(i + 1, len(experts)):
            b = experts[j]
            same = any(a.file in block and b.file in block for block in near)
            items.append(pair(a, b, count, 0.5 if same else 5.0))
    return {count: items}


def test_classical_mds_reproduces_planar_distances():
    rng = np.random.default_rng(0)
    points = rng.random((7, 2)) * 10
    distances = np.hypot(points[:, None, 0] - points[None, :, 0], points[:, None, 1] - points[None, :, 1])
    embedded = classical_mds(distances)
    recovered = np.hypot(embedded[:, None, 0] - embedded[None, :, 0], embedded[:, None, 1] - embedded[None, :, 1])
    assert np.allclose(recovered, distances, atol=1e-8)
    assert classical_mds(np.zeros((1, 1))).shape == (1, 2) and classical_mds(np.array([[0.0, 3.0], [3.0, 0.0]])).shape == (2, 2)


def test_cluster_order_keeps_close_objects_adjacent():
    groups = [[0, 3, 5], [1, 4], [2, 6]]
    n = 7
    distances = np.full((n, n), 10.0)
    for group in groups:
        for i in group:
            for j in group:
                distances[i, j] = 1.0
    np.fill_diagonal(distances, 0.0)
    order = cluster_order(distances)
    assert sorted(order) == list(range(n))
    position = {value: k for k, value in enumerate(order)}
    for group in groups:
        spots = sorted(position[i] for i in group)
        assert spots[-1] - spots[0] == len(group) - 1
    assert cluster_order(np.zeros((1, 1))) == [0]


def test_figure_modes_traces_and_nearest_pair():
    experts = [expert("a", "студент"), expert("b", "инженер"), expert("c", "ктн"), expert("d", "инженер")]
    similarities = block_pairs(5, experts, near=[{"a", "b"}, {"c", "d"}])
    fig = plot_similarity_plotly(experts, similarities)
    heatmaps = [t for t in fig.data if t.type == "heatmap"]
    assert len(heatmaps) == 2 and [t.visible for t in heatmaps] == [True, False]
    labels = list(heatmaps[0].x)
    assert sorted(labels) == sorted(f"Эксперт {f}" for f in "abcd")
    z = np.array(heatmaps[0].z, dtype=float)
    assert np.allclose(z, z.T, equal_nan=True) and np.isnan(np.diag(z)).all()
    position = {name: k for k, name in enumerate(labels)}
    for group in ({"Эксперт a", "Эксперт b"}, {"Эксперт c", "Эксперт d"}):
        spots = sorted(position[name] for name in group)
        assert spots[1] - spots[0] == 1 and z[spots[0], spots[1]] == pytest.approx(0.5)
    link = [t for t in fig.data if t.type == "scatter" and t.mode == "lines"][0]
    points = [t for t in fig.data if t.type == "scatter" and t.mode == "markers+text"][0]
    ends = {points.text[next(k for k in range(len(points.x)) if np.isclose(points.x[k], x) and np.isclose(points.y[k], y))]
            for x, y in zip(link.x, link.y)}
    assert ends in ({"Эксперт a", "Эксперт b"}, {"Эксперт c", "Эксперт d"})
    assert "ближайшая пара" in fig.layout.title.text and "расстояние 0.50" in fig.layout.title.text
    assert [t.name for t in fig.data if t.type == "scatter" and t.mode == "markers" and t.name] == ["студент", "инженер", "ктн"]
    ticks = fig.layout.xaxis.ticktext
    assert any(COLORS["ктн"] in text for text in ticks) and all(text.startswith("<span") for text in ticks)


def test_buttons_switch_between_overall_and_variants():
    experts = [expert("a"), expert("b"), expert("c")]
    similarities = {
        5: [pair(experts[0], experts[1], 5, 1.0), pair(experts[0], experts[2], 5, 4.0), pair(experts[1], experts[2], 5, 3.0)],
        10: [pair(experts[0], experts[1], 10, 2.0)],
    }
    fig = plot_similarity_plotly(experts, similarities)
    buttons = fig.layout.updatemenus[0].buttons
    assert [b.label for b in buttons] == ["все варианты (среднее)", "5 сторон", "10 сторон"]
    for k, button in enumerate(buttons):
        visible = button.args[0]["visible"]
        assert len(visible) == len(fig.data) and visible[: 3 * 3] == [i // 3 == k for i in range(9)] and all(visible[9:])
        assert {"title", "xaxis.tickvals", "xaxis.ticktext", "yaxis.tickvals", "yaxis.ticktext"} <= set(button.args[1])
    overall = overall_pairs(similarities)
    heat = [t for t in fig.data if t.type == "heatmap"][0]
    z = np.array(heat.z, dtype=float)
    assert np.nanmin(z) == pytest.approx(min(o.distance for o in overall))
    ten = [t for t in fig.data if t.type == "heatmap"][2]
    assert not np.isnan(np.array(ten.z, dtype=float)).all() and len(ten.x) == 2


def test_missing_pairs_stay_blank_in_the_overall_matrix():
    a, b, c = expert("a"), expert("b"), expert("c")
    similarities = {5: [pair(a, b, 5, 1.0)], 10: [pair(b, c, 10, 2.0)]}
    fig = plot_similarity_plotly([a, b, c], similarities)
    z = np.array([t for t in fig.data if t.type == "heatmap"][0].z, dtype=float)
    assert np.isnan(z).sum() == 3 + 2  # диагональ и пара a–c, у которой нет общих вариантов


def test_duplicate_names_get_file_suffix_and_empty_input_is_rejected():
    a, b = expert("a", name="Иванов"), expert("b", name="Иванов")
    fig = plot_similarity_plotly([a, b], {5: [pair(a, b, 5, 1.0)]})
    assert sorted(fig.data[0].x) == ["Иванов [a]", "Иванов [b]"]
    with pytest.raises(ValueError):
        plot_similarity_plotly([a, b], {})
    assert isinstance(overall_pairs({5: [pair(a, b, 5, 1.0)]})[0], OverallPair)
