import numpy as np
import pytest

from src.optimization import StepVariants, greedy_variants, select_azimuth_sides
from src.precision import polyline_scheme
from src.visualization import plot_variants_mpl, plot_variants_plotly


def test_variants_match_greedy_selection(chain, accuracy):
    steps = greedy_variants(chain, polyline_scheme(chain), accuracy, 3)
    selection = select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 3, "greedy")
    assert sorted(s.chosen for s in steps) == selection.sides
    assert [len(s.sigmas) for s in steps] == [4, 3, 2]
    assert all(s.best == pytest.approx(min(s.sigmas)) for s in steps)
    assert steps[-1].best == pytest.approx(selection.max_sigma)
    assert all(np.isfinite(s.sigmas).all() for s in steps)


def test_variants_plots(chain, accuracy):
    steps = greedy_variants(chain, polyline_scheme(chain), accuracy, 3)
    assert len(plot_variants_plotly(steps).data) == 3
    assert len(plot_variants_mpl(steps).axes) >= 3


def test_plots_handle_identical_sigmas():
    same = StepVariants(1, (0, 1), [(0, 1), (1, 2)], np.full(2, 0.01368327090725608))
    assert same.bin_count(40) == 1
    assert len(plot_variants_plotly([same]).data) == 1
    assert len(plot_variants_mpl([same]).axes) >= 1
