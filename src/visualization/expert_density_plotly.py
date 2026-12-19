import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from src.experts import COUNTS, MODES, STATUSES, Expert, choice_density, choice_points, default_bandwidth, grid_axes, mode_label
from src.network import Network

from .common import coordinates
from .zones import zone_trace

ALL = "все"

# Управление в браузере: режим, статус, специальность и радиус ядра (ползунок) пересчитывают карту на лету.
# `{plot_id}` подставляет plotly; __CONFIG__ — данные (середины сторон по экспертам, сетка, границы радиуса).
CONTROLS_JS = r"""
(function () {
  var CFG = __CONFIG__;
  var ALL = CFG.all;
  var gd = document.getElementById('{plot_id}');
  var bw = CFG.bandwidth;

  function make(tag, props, children) {
    var e = document.createElement(tag);
    Object.assign(e, props || {});
    (children || []).forEach(function (c) { e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); });
    return e;
  }
  function fill(select, values, labels, current) {
    while (select.firstChild) select.removeChild(select.firstChild);
    values.forEach(function (v, i) { select.appendChild(make('option', {value: v, textContent: labels ? labels[i] : v})); });
    select.value = values.indexOf(current) >= 0 ? current : values[0];
  }

  var modeEl = make('select'), statusEl = make('select'), specEl = make('select');
  var sliderEl = make('input', {type: 'range', min: 0, max: 1000, step: 1});
  var valueEl = make('b');
  sliderEl.style.width = '320px';
  sliderEl.value = Math.round(1000 * Math.log(bw.value / bw.min) / Math.log(bw.max / bw.min));
  var bar = make('div', {}, [
    make('label', {}, ['Режим: ', modeEl]),
    make('label', {}, ['Статус: ', statusEl]),
    make('label', {}, ['Специальность: ', specEl]),
    make('label', {}, ['Радиус ядра, м: ', sliderEl, ' ', valueEl]),
  ]);
  bar.style.cssText = 'font: 14px sans-serif; display: flex; gap: 24px; flex-wrap: wrap; align-items: center; padding: 8px 0';
  gd.parentNode.insertBefore(bar, gd);

  function counts(mode) { return mode === 'all' ? CFG.counts : [Number(mode)]; }
  function givers(mode) {
    var cs = counts(mode);
    return CFG.experts.filter(function (e) { return cs.some(function (c) { return e.v[c]; }); });
  }
  function bandwidth() { return bw.min * Math.pow(bw.max / bw.min, Number(sliderEl.value) / 1000); }

  function selection(mode, status, specialty) {
    var pool = CFG.experts.filter(function (e) {
      return (status === ALL || e.s === status) && (specialty === ALL || e.p === specialty);
    });
    var out = {x: [], y: [], w: [], n: 0}, people = {};
    counts(mode).forEach(function (c) {
      var given = pool.filter(function (e) { return e.v[c]; });
      given.forEach(function (e) {
        e.v[c].x.forEach(function (x, k) { out.x.push(x); out.y.push(e.v[c].y[k]); out.w.push(1 / given.length); });
        people[e.i] = true;
      });
    });
    out.n = Object.keys(people).length;
    return out;
  }

  function density(state, h) {
    var xs = CFG.xs, ys = CFG.ys, n = state.w.length, nx = xs.length, ny = ys.length;
    var norm = h * Math.sqrt(2 * Math.PI), gx = [], gy = [], k, i, j, u;
    for (k = 0; k < n; k++) {
      var a = new Float64Array(nx), b = new Float64Array(ny);
      for (i = 0; i < nx; i++) { u = (xs[i] - state.x[k]) / h; a[i] = Math.exp(-0.5 * u * u) / norm; }
      for (j = 0; j < ny; j++) { u = (ys[j] - state.y[k]) / h; b[j] = state.w[k] * Math.exp(-0.5 * u * u) / norm; }
      gx.push(a); gy.push(b);
    }
    var z = [];
    for (j = 0; j < ny; j++) {
      var row = new Float64Array(nx);
      for (k = 0; k < n; k++) {
        var wy = gy[k][j];
        if (wy < 1e-12) continue;
        for (i = 0; i < nx; i++) row[i] += wy * gx[k][i];
      }
      z.push(Array.prototype.map.call(row, function (v) { return Math.round(v * 1e6 * 100) / 100; }));
    }
    return z;
  }

  function refresh() {
    var state = selection(modeEl.value, statusEl.value, specEl.value);
    var h = bandwidth();
    valueEl.textContent = h.toFixed(0);
    var parts = [CFG.modeNames[modeEl.value]];
    if (statusEl.value !== ALL) parts.push(statusEl.value);
    if (specEl.value !== ALL) parts.push(specEl.value);
    var label = parts.join(' · ') + (state.n ? ' (' + state.n + ' эксп.)' : ': нет экспертов');
    var z = state.n ? density(state, h) : CFG.ys.map(function () { return CFG.xs.map(function () { return 0; }); });
    Plotly.restyle(gd, {z: [z], name: [label]}, [0]);
    Plotly.relayout(gd, {'title.text': 'Плотность выбора экспертов: ' + label + ', радиус ядра ' + h.toFixed(0) + ' м'});
  }
  function fillFilters() {
    var pool = givers(modeEl.value);
    var statuses = pool.map(function (e) { return e.s; }), specs = pool.map(function (e) { return e.p; });
    fill(statusEl, [ALL].concat(CFG.statusOrder.filter(function (s) { return statuses.indexOf(s) >= 0; })), null, statusEl.value);
    fill(specEl, [ALL].concat(CFG.specialtyOrder.filter(function (s) { return specs.indexOf(s) >= 0; })), null, specEl.value);
  }

  fill(modeEl, CFG.modes, CFG.modes.map(function (m) { return CFG.modeNames[m]; }), modeEl.value);
  modeEl.addEventListener('change', function () { fillFilters(); refresh(); });
  statusEl.addEventListener('change', refresh);
  specEl.addEventListener('change', refresh);
  sliderEl.addEventListener('input', refresh);
  fillFilters();
  valueEl.textContent = bw.value.toFixed(0);
})();
"""


def _mode_key(count: int | None) -> str:
    return "all" if count is None else str(count)


def _label(count: int | None, parts: tuple[str, ...], people: int) -> str:
    return " · ".join([mode_label(count), *parts]) + f" ({people} эксп.)"


def _filters(experts: list[Expert]) -> list[tuple[tuple[str, ...], list[Expert]]]:
    """Все эксперты, затем каждая группа по статусу и по специальности (отдельно)."""
    groups: list[tuple[tuple[str, ...], list[Expert]]] = [((), experts)]
    groups += [((s,), [e for e in experts if e.status == s]) for s in STATUSES]
    groups += [((p,), [e for e in experts if e.specialty == p]) for p in sorted({e.specialty for e in experts})]
    return groups


def _network_traces(net: Network, pts: np.ndarray) -> list[go.Scatter]:
    edges = net.edges()
    line_x = [c for i, j in edges for c in (pts[i, 0], pts[j, 0], None)]
    line_y = [c for i, j in edges for c in (pts[i, 1], pts[j, 1], None)]
    known = sorted(net.known)
    traces = [
        go.Scatter(x=line_x, y=line_y, mode="lines", line=dict(color="rgba(40,40,40,0.55)", width=1), hoverinfo="skip", name="Стороны"),
        go.Scatter(x=pts[known, 0], y=pts[known, 1], mode="markers", marker=dict(size=12, color="blue", symbol="triangle-up"),
                   hoverinfo="skip", name="Исходные"),
    ]
    if net.zones:
        traces.insert(0, zone_trace(net))
    return traces


def _heatmap(xs: np.ndarray, ys: np.ndarray, z: np.ndarray, label: str, visible: bool = True) -> go.Heatmap:
    return go.Heatmap(
        x=xs, y=ys, z=np.round(z, 2), colorscale="YlOrRd", zmin=0, opacity=0.75, zsmooth="best", name=label, visible=visible,
        colorbar=dict(title="сторон/км²"), hovertemplate="%{z:.1f} сторон/км²<extra></extra>",
    )


def _layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=title, xaxis_title="Y (восток), м", yaxis_title="X (север), м", yaxis=dict(scaleanchor="x", scaleratio=1),
        template="plotly_white", height=800,
    )
    return fig


def plot_expert_density_plotly(
    net: Network, experts: list[Expert], bandwidth: float | None = None, cells: int = 150,
) -> go.Figure:
    """Плотность выбора сторон экспертами как тепловая карта поверх сети (без привязки к конкретным сторонам).

    Каждая выбранная сторона представлена серединой, середины сглаживаются гауссовым ядром с радиусом `bandwidth` (м):
    близкие середины усиливают друг друга. Значения — сторон на км². Выпадающий список переключает режим (5, 10, 15 сторон
    или все стороны вместе) и группу экспертов (все, по статусу или по специальности) при фиксированном радиусе;
    радиус и совместную фильтрацию по статусу и специальности даёт интерактивная страница (`write_expert_density_html`).
    """
    pts = coordinates(net)
    bandwidth = bandwidth or default_bandwidth(pts)
    xs, ys = grid_axes(pts, bandwidth, cells)
    states = []
    for count in MODES:
        for parts, members in _filters(experts):
            result = choice_density(pts, members, count, xs, ys, bandwidth)
            if result is not None:
                states.append((_label(count, parts, result[1]), result[0]))
    if not states:
        raise ValueError("Нет ни одного варианта экспертов для построения плотности")

    heatmaps = [_heatmap(xs, ys, z, label, visible=i == 0) for i, (label, z) in enumerate(states)]
    static = _network_traces(net, pts)
    buttons = [
        dict(
            label=label, method="update",
            args=[{"visible": [j == i for j in range(len(states))] + [True] * len(static)},
                  {"title": f"Плотность выбора экспертов: {label}, радиус ядра {bandwidth:.0f} м"}],
        )
        for i, (label, _) in enumerate(states)
    ]
    fig = _layout(go.Figure(heatmaps + static), f"Плотность выбора экспертов: {states[0][0]}, радиус ядра {bandwidth:.0f} м")
    fig.update_layout(updatemenus=[dict(buttons=buttons, direction="down", x=0.0, y=1.12, xanchor="left", yanchor="top")])
    return fig


def expert_density_figure(
    net: Network, experts: list[Expert], bandwidth: float | None = None,
    bandwidth_range: tuple[float, float] | None = None, cells: int = 200,
) -> tuple[go.Figure, str]:
    """Фигура с одной картой и скрипт управления: режим, статус, специальность и радиус ядра (ползунок, логарифмический).

    Фильтры по статусу и специальности действуют совместно. Скрипт передаётся в `write_html(post_script=...)`;
    сетка рассчитана на наибольший радиус диапазона (по умолчанию от ¼ до 4 начального радиуса).
    """
    pts = coordinates(net)
    bandwidth = bandwidth or default_bandwidth(pts)
    low, high = bandwidth_range or (bandwidth / 4, bandwidth * 4)
    if not 0 < low < high or not low <= bandwidth <= high:
        raise ValueError("Нужно 0 < min < max и min <= bandwidth <= max")
    xs, ys = grid_axes(pts, high, cells)

    modes = [c for c in MODES if choice_points(pts, experts, c) is not None]
    if not modes:
        raise ValueError("Нет ни одного варианта экспертов для построения плотности")
    rows = []
    for index, e in enumerate(experts):
        variants = {}
        for c in COUNTS:
            if e.gave(c):
                mids = np.array([(pts[i] + pts[j]) / 2 for i, j in e.sides[c]])
                variants[str(c)] = {"x": np.round(mids[:, 0], 1).tolist(), "y": np.round(mids[:, 1], 1).tolist()}
        if variants:
            rows.append({"i": index, "s": e.status, "p": e.specialty, "v": variants})

    count = modes[0]
    z, people = choice_density(pts, experts, count, xs, ys, bandwidth)
    label = _label(count, (), people)
    config = {
        "all": ALL, "xs": xs.tolist(), "ys": ys.tolist(), "experts": rows, "counts": list(COUNTS),
        "modes": [_mode_key(c) for c in modes], "modeNames": {_mode_key(c): mode_label(c) for c in MODES},
        "statusOrder": list(STATUSES), "specialtyOrder": sorted({e.specialty for e in experts}),
        "bandwidth": {"min": low, "max": high, "value": bandwidth},
    }
    fig = _layout(
        go.Figure([_heatmap(xs, ys, z, label), *_network_traces(net, pts)]),
        f"Плотность выбора экспертов: {label}, радиус ядра {bandwidth:.0f} м",
    )
    return fig, CONTROLS_JS.replace("__CONFIG__", json.dumps(config, ensure_ascii=False))


def write_expert_density_html(path: str | Path, net: Network, experts: list[Expert], **kwargs) -> Path:
    """Сохраняет интерактивную страницу с картой плотности и элементами управления (открывайте файл в браузере)."""
    fig, script = expert_density_figure(net, experts, **kwargs)
    path = Path(path)
    fig.write_html(path, include_plotlyjs="cdn", post_script=script)
    return path
