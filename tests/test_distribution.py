from itertools import combinations

import numpy as np
import pytest

from src.optimization import Distribution, Sampling, sigma_distribution
from src.optimization.selection import build_problem
from src.precision import polyline_scheme
from src.visualization import plot_distribution_mpl, plot_distribution_plotly


def test_batch_matches_single(chain, accuracy):
    p = build_problem(chain, polyline_scheme(chain), accuracy)
    combos = np.array(list(combinations(range(len(p.sides)), 2)))
    assert np.allclose(p.variance_batch(combos), [p.variance(c) for c in combos])


def test_exact_distribution_covers_all_combinations(chain, accuracy):
    p = build_problem(chain, polyline_scheme(chain), accuracy)
    dist = sigma_distribution(chain, polyline_scheme(chain), accuracy, 2)
    expected = sorted(p.sigma(c) for c in combinations(range(len(p.sides)), 2))
    assert dist.exact and dist.total == len(dist.sigmas) == 6
    assert dist.sigmas == pytest.approx(expected)
    assert dist.optimum == pytest.approx(expected[0])
    assert dist.share(0) >= 1 / 6
    assert dist.variants(10) == pytest.approx(6)


def test_sampled_distribution_is_consistent(chain, accuracy):
    exact = sigma_distribution(chain, polyline_scheme(chain), accuracy, 2)
    sampled = sigma_distribution(chain, polyline_scheme(chain), accuracy, 2, samples=2000, exact_limit=1)
    low, high = sampled.interval(0.05)
    assert not sampled.exact and len(sampled.sigmas) == 2000
    assert sampled.optimum == pytest.approx(exact.optimum)
    assert low <= exact.share(0.05) <= high


def test_distribution_plots(chain, accuracy):
    dists = [sigma_distribution(chain, polyline_scheme(chain), accuracy, k) for k in (1, 2)]
    assert len(plot_distribution_plotly(dists).data) == 6
    assert len(plot_distribution_mpl(dists).axes) == 4


def test_distribution_plots_handle_identical_sigmas():
    same = Distribution(1, 2, True, np.full(2, 0.0137), 0.0137, 0.0137)
    assert same.bin_count(60) == 1
    assert len(plot_distribution_plotly([same]).data) == 3
    assert len(plot_distribution_mpl([same]).axes) == 2


def test_sampled_distribution_is_consistent(chain, accuracy):
    exact = sigma_distribution(chain, polyline_scheme(chain), accuracy, 2)
    sampled = sigma_distribution(chain, polyline_scheme(chain), accuracy, 2, Sampling(samples=2000, exact_limit=1))
    low, high = sampled.interval(0.05)
    assert not sampled.exact and len(sampled.sigmas) == 2000
    assert sampled.optimum == pytest.approx(exact.optimum)
    assert low <= exact.share(0.05) <= high


@pytest.mark.parametrize("samples", [1, 777, 25_000])
def test_sample_count_is_explicit(chain, accuracy, samples):
    dist = sigma_distribution(chain, polyline_scheme(chain), accuracy, 2, Sampling(samples=samples, exact_limit=0))
    assert not dist.exact and len(dist.sigmas) == samples


def test_sampling_from_toml(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[distribution]\nsamples = 5000\nexact_limit = 10\n")
    assert Sampling.from_toml(path) == Sampling(samples=5000, exact_limit=10)
    path.write_text("")
    assert Sampling.from_toml(path) == Sampling()


def test_sampling_rejects_bad_values():
    with pytest.raises(ValueError):
        Sampling(samples=0)
