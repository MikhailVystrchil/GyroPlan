import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from src.experts import (
    Expert, choice_density, choice_points, default_bandwidth, gaussian_density, grid_axes, mode_label, side_midpoints,
)
from src.geometry import Point
from src.network import Network
from src.visualization.expert_density_plotly import (
    expert_density_figure, plot_expert_density_plotly, write_expert_density_html,
)

PTS = np.array([(100.0, 100.0), (300.0, 100.0), (300.0, 500.0), (700.0, 500.0), (900.0, 300.0), (900.0, 100.0), (500.0, 100.0)])


def expert(name, status, sides, count):
    return Expert(name, name, "М", status, "", {count: tuple(sides)})


def cell_area(xs, ys):
    return float(np.diff(xs)[0] * np.diff(ys)[0])


def network():
    return Network([Point(y, x) for x, y in PTS], {0, 4}, [list(range(len(PTS)))])


def sample_experts():
    edges = network().edges()
    return [
        Expert("a", "a", "Маркшейдерское дело", "студент", "", {5: tuple(edges[:5]), 10: ()}),
        Expert("b", "b", "Геодезия", "инженер", "", {5: tuple(edges[1:]), 10: ()}),
        Expert("c", "c", "Маркшейдерское дело", "инженер", "", {5: tuple(edges[1:]), 10: ()}),
    ]


def test_midpoints():
    assert side_midpoints(PTS, [(0, 1), (2, 3)]).tolist() == [[200.0, 100.0], [500.0, 500.0]]
    assert side_midpoints(PTS, []).shape == (0, 2)


def test_density_mass_equals_number_of_sides():
    bandwidth = 60.0
    xs, ys = grid_axes(PTS, bandwidth)
    experts = [expert("a", "студент", [(0, 1), (2, 3)], 2), expert("b", "инженер", [(1, 2), (3, 4)], 2)]
    z, n = choice_density(PTS, experts, 2, xs, ys, bandwidth)
    assert n == 2
    assert z.sum() * cell_area(xs, ys) / 1e6 == pytest.approx(2.0, rel=0.03)


def test_peak_is_at_the_midpoint_and_close_midpoints_reinforce():
    bandwidth = 50.0
    xs, ys = grid_axes(PTS, bandwidth)
    a = expert("a", "студент", [(0, 1)], 1)
    one, _ = choice_density(PTS, [a], 1, xs, ys, bandwidth)
    iy, ix = np.unravel_index(one.argmax(), one.shape)
    assert abs(xs[ix] - 200) <= 5 and abs(ys[iy] - 100) <= 5
    same, _ = choice_density(PTS, [a, expert("b", "инженер", [(0, 1)], 1)], 1, xs, ys, bandwidth)
    apart, _ = choice_density(PTS, [a, expert("b", "инженер", [(3, 4)], 1)], 1, xs, ys, bandwidth)
    assert same.max() == pytest.approx(one.max()) and apart.max() == pytest.approx(one.max() / 2, rel=0.01)


def test_narrow_kernel_localizes_better():
    xs, ys = grid_axes(PTS, 200.0)
    a = expert("a", "студент", [(0, 1)], 1)
    wide, _ = choice_density(PTS, [a], 1, xs, ys, 200.0)
    narrow, _ = choice_density(PTS, [a], 1, xs, ys, 30.0)
    assert narrow.max() > 10 * wide.max()


def test_all_sides_mode_pools_variants():
    experts = [expert("a", "студент", [(0, 1), (1, 2)], 5), expert("b", "инженер", [(2, 3)], 10)]
    mids, weights, people = choice_points(PTS, experts, None)
    assert people == 2 and len(mids) == 3 and weights.sum() == pytest.approx(3.0)
    xs, ys = grid_axes(PTS, 120.0)  # запас сетки в три радиуса ядра: масса не обрезается у границы
    pooled, _ = choice_density(PTS, experts, None, xs, ys, 60.0)
    assert pooled.sum() * cell_area(xs, ys) / 1e6 == pytest.approx(3.0, rel=0.03)
    assert mode_label(None) == "все стороны" and mode_label(10) == "10 сторон"
    assert choice_points(PTS, [], None) is None


def test_no_experts_with_variant_gives_none():
    xs, ys = grid_axes(PTS, 50.0)
    assert choice_density(PTS, [expert("a", "студент", [(0, 1)], 1)], 5, xs, ys, 50.0) is None
    assert choice_density(PTS, [], 5, xs, ys, 50.0) is None


def test_default_bandwidth_and_grid():
    assert default_bandwidth(PTS) == pytest.approx(0.04 * 800)
    xs, ys = grid_axes(PTS, 30.0, cells=100)
    assert xs[0] <= 100 - 45 and xs[-1] >= 900 + 45 - 1e-6 and ys[0] <= 100 - 45 and ys[-1] >= 500 + 45 - 1e-6
    assert gaussian_density(np.zeros((0, 2)), np.zeros(0), xs, ys, 30.0).shape == (len(ys), len(xs))


def test_static_figure_has_state_per_mode_and_group():
    fig = plot_expert_density_plotly(network(), sample_experts(), bandwidth=60.0)
    heatmaps = [t for t in fig.data if t.type == "heatmap"]
    assert [t.name for t in heatmaps] == [
        "5 сторон (3 эксп.)", "5 сторон · студент (1 эксп.)", "5 сторон · инженер (2 эксп.)",
        "5 сторон · Геодезия (1 эксп.)", "5 сторон · Маркшейдерское дело (2 эксп.)",
        "все стороны (3 эксп.)", "все стороны · студент (1 эксп.)", "все стороны · инженер (2 эксп.)",
        "все стороны · Геодезия (1 эксп.)", "все стороны · Маркшейдерское дело (2 эксп.)",
    ]
    assert [t.visible for t in heatmaps] == [True] + [False] * 9
    buttons = fig.layout.updatemenus[0].buttons
    assert len(buttons) == 10
    for i, button in enumerate(buttons):
        visible = button.args[0]["visible"]
        assert len(visible) == len(fig.data) and visible[:10] == [j == i for j in range(10)] and all(visible[10:])


def test_figures_require_some_variant():
    with pytest.raises(ValueError):
        plot_expert_density_plotly(network(), [expert("a", "студент", [(0, 1)], 1)])
    with pytest.raises(ValueError):
        expert_density_figure(network(), [expert("a", "студент", [(0, 1)], 1)])


def config_of(script):
    return json.loads(re.search(r"var CFG = (.*);\n", script).group(1))


def test_interactive_figure_and_config():
    fig, script = expert_density_figure(network(), sample_experts(), bandwidth=80.0, bandwidth_range=(20.0, 320.0))
    assert len([t for t in fig.data if t.type == "heatmap"]) == 1 and fig.data[0].type == "heatmap"
    assert fig.data[0].name == "5 сторон (3 эксп.)"
    assert "__CONFIG__" not in script and "{plot_id}" in script
    config = config_of(script)
    assert config["modes"] == ["5", "all"] and config["counts"] == [5, 10, 15]
    assert config["specialtyOrder"] == ["Геодезия", "Маркшейдерское дело"] and "студент" in config["statusOrder"]
    assert config["bandwidth"] == {"min": 20.0, "max": 320.0, "value": 80.0}
    assert config["modeNames"] == {"5": "5 сторон", "10": "10 сторон", "15": "15 сторон", "all": "все стороны"}
    assert [(e["i"], e["s"], e["p"]) for e in config["experts"]] == [
        (0, "студент", "Маркшейдерское дело"), (1, "инженер", "Геодезия"), (2, "инженер", "Маркшейдерское дело"),
    ]
    variant = config["experts"][1]["v"]
    assert list(variant) == ["5"] and len(variant["5"]["x"]) == len(variant["5"]["y"]) == 5
    with pytest.raises(ValueError):
        expert_density_figure(network(), sample_experts(), bandwidth=10.0, bandwidth_range=(20.0, 320.0))
    with pytest.raises(ValueError):
        expert_density_figure(network(), sample_experts(), bandwidth=50.0, bandwidth_range=(50.0, 50.0))


def test_html_contains_script_with_plot_id(tmp_path):
    path = write_expert_density_html(tmp_path / "density.html", network(), sample_experts(), bandwidth=80.0)
    html = path.read_text(encoding="utf-8")
    assert "getElementById('{plot_id}')" not in html and "var CFG = " in html
    div_id = re.search(r'<div id="([0-9a-f-]+)" class="plotly-graph-div"', html).group(1)
    assert f"getElementById('{div_id}')" in html


HARNESS = r"""
const fs = require('fs');
const calls = [], made = [];
class El {
  constructor(tag) { this.tag = tag; this.children = []; this.style = {}; this.listeners = {}; this.value = ''; made.push(this); }
  appendChild(c) { this.children.push(c); return c; }
  removeChild(c) { this.children = this.children.filter(x => x !== c); }
  get firstChild() { return this.children[0] || null; }
  addEventListener(type, fn) { this.listeners[type] = fn; }
  insertBefore() {}
}
const gd = new El('div'); gd.id = 'plot'; gd.parentNode = new El('div');
global.document = { createElement: tag => new El(tag), createTextNode: text => ({text}), getElementById: () => gd };
global.Plotly = { restyle: (g, update, idx) => calls.push({kind: 'restyle', update, idx}), relayout: (g, update) => calls.push({kind: 'relayout', update}) };
eval(fs.readFileSync(process.argv[2], 'utf8').replace('{plot_id}', 'plot'));
const [modeEl, statusEl, specEl] = made.filter(e => e.tag === 'select');
const slider = made.find(e => e.tag === 'input');
const last = kind => calls.filter(c => c.kind === kind).pop();
const values = el => el.children.map(o => o.value);
const out = {initial: {mode: modeEl.value, status: values(statusEl), spec: values(specEl)}};
slider.value = 500; slider.listeners.input();
out.afterSlider = last('restyle'); out.sliderTitle = last('relayout').update['title.text'];
modeEl.value = 'all'; modeEl.listeners.change();
statusEl.value = 'инженер'; statusEl.listeners.change();
specEl.value = 'Маркшейдерское дело'; specEl.listeners.change();
out.both = last('restyle');
specEl.value = 'Геодезия'; specEl.listeners.change();
statusEl.value = 'студент'; statusEl.listeners.change();
out.empty = last('restyle');
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="нужен node для проверки скрипта управления")
def test_script_matches_python_density(tmp_path):
    net, experts = network(), sample_experts()
    fig, script = expert_density_figure(net, experts, bandwidth=80.0, bandwidth_range=(20.0, 320.0), cells=60)
    (tmp_path / "controls.js").write_text(script, encoding="utf-8")
    (tmp_path / "harness.js").write_text(HARNESS, encoding="utf-8")
    result = subprocess.run(["node", str(tmp_path / "harness.js"), str(tmp_path / "controls.js")], capture_output=True, text=True, check=True)
    out = json.loads(result.stdout)
    config = config_of(script)
    assert out["initial"] == {"mode": "5", "status": ["все", "студент", "инженер"], "spec": ["все", "Геодезия", "Маркшейдерское дело"]}

    def expected(indices, weight_of, bandwidth):
        points, weights = [], []
        for i in indices:
            v = config["experts"][i]["v"]["5"]
            points += list(zip(v["x"], v["y"]))
            weights += [weight_of] * len(v["x"])
        z = gaussian_density(np.array(points), np.array(weights), np.array(config["xs"]), np.array(config["ys"]), bandwidth)
        return np.round(z * 1e6, 2)

    middle = 20.0 * (320.0 / 20.0) ** 0.5
    z = np.array(out["afterSlider"]["update"]["z"][0])
    assert z.shape == (len(config["ys"]), len(config["xs"])) and out["afterSlider"]["idx"] == [0]
    assert np.abs(z - expected([0, 1, 2], 1 / 3, middle)).max() < 0.02
    assert f"{middle:.0f}" in out["sliderTitle"]

    both = out["both"]["update"]
    assert both["name"] == ["все стороны · инженер · Маркшейдерское дело (1 эксп.)"]
    assert np.abs(np.array(both["z"][0]) - expected([2], 1.0, middle)).max() < 0.02

    empty = out["empty"]["update"]
    assert empty["name"] == ["все стороны · студент · Геодезия: нет экспертов"]
    assert np.array(empty["z"][0]).shape == (len(config["ys"]), len(config["xs"])) and not np.array(empty["z"][0]).any()
