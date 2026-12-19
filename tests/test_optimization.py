from dataclasses import replace
from pathlib import Path

import pytest

from src.loaders import load_network
from src.optimization import select_azimuth_sides
from src.optimization import selection as selection_module
from src.precision import azimuth_scheme, polyline_scheme, predict_precision

DXF = Path(__file__).parent.parent / "data" / "network.dxf"


def max_sigma(net, accuracy):
    return predict_precision(net, polyline_scheme(net) + azimuth_scheme(net), accuracy).sigma_p.max()


def test_single_side_matches_brute_force(chain, accuracy):
    brute = {s: max_sigma(replace(chain, azimuths=[s]), accuracy) for s in chain.edges()}
    selection = select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 1, "greedy")
    assert selection.max_sigma == pytest.approx(min(brute.values()))
    assert brute[selection.sides[0]] == pytest.approx(min(brute.values()))


@pytest.mark.parametrize("method", ["greedy", "swap", "exhaustive"])
def test_selection_matches_recomputed_precision(chain, accuracy, method):
    selection = select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 2, method)
    assert max_sigma(replace(chain, azimuths=selection.sides), accuracy) == pytest.approx(selection.max_sigma)
    assert selection.baseline_max_sigma == pytest.approx(max_sigma(chain, accuracy))


def test_swap_matches_exhaustive(chain, accuracy):
    observations = polyline_scheme(chain)
    swap = select_azimuth_sides(chain, observations, accuracy, 2, "swap")
    exact = select_azimuth_sides(chain, observations, accuracy, 2, "exhaustive")
    assert swap.sides == exact.sides


def test_more_sides_never_worsen_precision(chain, accuracy):
    sigmas = [select_azimuth_sides(chain, polyline_scheme(chain), accuracy, k).max_sigma for k in (1, 2, 3)]
    assert sigmas == sorted(sigmas, reverse=True)


def test_measured_sides_are_not_candidates(chain, accuracy):
    chain.add_azimuth(0, 2)
    observations = polyline_scheme(chain) + azimuth_scheme(chain)
    selection = select_azimuth_sides(chain, observations, accuracy, 2)
    assert (0, 2) not in selection.sides


def test_exhaustive_refuses_huge_search(chain, accuracy, monkeypatch):
    monkeypatch.setattr(selection_module, "EXHAUSTIVE_LIMIT", 3)
    with pytest.raises(ValueError):
        select_azimuth_sides(chain, polyline_scheme(chain), accuracy, 2, "exhaustive")


def test_real_network_single_and_pair(accuracy):
    net = load_network(DXF)
    one = select_azimuth_sides(net, polyline_scheme(net), accuracy, 1, "greedy")
    assert one.sides == [(59, 60)] and one.max_sigma == pytest.approx(0.178, abs=1e-3)
    two = select_azimuth_sides(net, polyline_scheme(net), accuracy, 2, "swap")
    assert two.sides == [(43, 44), (77, 78)] and two.max_sigma == pytest.approx(0.138, abs=1e-3)
