from src.visualization.sides_plotly import HOVER_POINTS, plot_sides_plotly


def test_hover_shows_only_point_indices_in_large_font(chain):
    fig = plot_sides_plotly(chain, font_size=30)
    hover = next(t for t in fig.data if t.hovertemplate)
    assert hover.hovertemplate == "%{text}<extra></extra>"
    assert list(hover.text[::HOVER_POINTS]) == ["0–2", "1–4", "2–3", "3–4"]
    assert set(hover.text) == {"0–2", "1–4", "2–3", "3–4"} and len(hover.text) == 4 * HOVER_POINTS
    assert fig.layout.hoverlabel.font.size == 30
    assert all(t.hoverinfo == "skip" for t in fig.data if t is not hover)


def test_hover_markers_lie_on_their_sides(chain):
    fig = plot_sides_plotly(chain)
    hover = next(t for t in fig.data if t.hovertemplate)
    for label, x, y in zip(hover.text, hover.x, hover.y):
        i, j = map(int, label.split("–"))
        (x1, y1), (x2, y2) = (chain.points[i].y, chain.points[i].x), (chain.points[j].y, chain.points[j].x)
        assert min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9
        assert abs((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) < 1e-6
