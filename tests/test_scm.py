"""Part 3: SCM core properties over 500 random linear models (SPEC sections 2.2-2.3).

Models here come from a deliberately broad test distribution, wider than the L1 generator:
up to 8 nodes, dense or sparse, large and small weights, some zero-noise variables.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from causalworld.core.scm import LinearSCM

N_MODELS = 500


def random_scm(seed: int) -> LinearSCM:
    rng = np.random.default_rng(seed)
    d = int(rng.integers(1, 9))
    density = rng.uniform(0.1, 0.9)
    mask = np.triu(rng.uniform(size=(d, d)) < density, k=1)
    weights = rng.choice([-1, 1], size=(d, d)) * rng.uniform(0.1, 2.0, size=(d, d))
    a = np.where(mask, weights, 0.0)
    c = rng.uniform(-5, 5, size=d)
    sigma = rng.uniform(0.1, 3.0, size=d)
    sigma[rng.uniform(size=d) < 0.1] = 0.0
    return LinearSCM(A=a, c=c, sigma=sigma)


def random_do(rng: np.random.Generator, d: int) -> dict[int, float]:
    k = int(rng.integers(0, d + 1))
    targets = rng.choice(d, size=k, replace=False)
    return {int(t): float(rng.uniform(-10, 10)) for t in targets}


models = settings(max_examples=N_MODELS, derandomize=True, deadline=None)
seeds = st.integers(min_value=0, max_value=2**32 - 1)


@models
@given(seed=seeds)
def test_structural_equations_hold(seed: int) -> None:
    scm = random_scm(seed)
    eps = np.random.default_rng(seed + 1).standard_normal((50, scm.d))
    x = scm.sample(eps)
    np.testing.assert_allclose(x - scm.c - x @ scm.A, scm.sigma * eps, atol=1e-9)


@models
@given(seed=seeds)
def test_do_sets_targets_and_spares_non_descendants(seed: int) -> None:
    scm = random_scm(seed)
    rng = np.random.default_rng(seed + 2)
    eps = rng.standard_normal((30, scm.d))
    do = random_do(rng, scm.d)
    x0, x1 = scm.sample(eps), scm.sample(eps, do)
    for i, v in do.items():
        assert np.all(x1[:, i] == v)
    untouched = set(range(scm.d)) - set(do) - scm.descendants(do)
    for i in untouched:
        np.testing.assert_array_equal(x1[:, i], x0[:, i])


@models
@given(seed=seeds)
def test_closed_form_mean_and_cov_match_monte_carlo(seed: int) -> None:
    scm = random_scm(seed)
    rng = np.random.default_rng(seed + 3)
    do = random_do(rng, scm.d)
    n = 20_000
    x = scm.sample(rng.standard_normal((n, scm.d)), do)
    mean, cov = scm.mean(do), scm.cov(do)
    sd = np.sqrt(np.diag(cov))
    se = sd / np.sqrt(n)
    assert np.all(np.abs(x.mean(axis=0) - mean) <= 5 * se + 1e-9)
    # variance: SE of a Gaussian sample variance is var * sqrt(2 / (n - 1))
    var_se = np.diag(cov) * np.sqrt(2 / (n - 1))
    assert np.all(np.abs(x.var(axis=0, ddof=1) - np.diag(cov)) <= 6 * var_se + 1e-9)


@models
@given(seed=seeds)
def test_abduction_recovers_noise(seed: int) -> None:
    scm = random_scm(seed)
    eps = np.random.default_rng(seed + 4).standard_normal((20, scm.d))
    np.testing.assert_allclose(scm.abduct(scm.sample(eps)), scm.sigma * eps, atol=1e-9)


@models
@given(seed=seeds)
def test_counterfactual_equals_rerun_with_same_noise(seed: int) -> None:
    """The defining property: a counterfactual reuses the unit's own noise (brief section 9)."""
    scm = random_scm(seed)
    rng = np.random.default_rng(seed + 5)
    eps = rng.standard_normal((20, scm.d))
    do = random_do(rng, scm.d)
    x = scm.sample(eps)
    np.testing.assert_allclose(scm.counterfactual(x, do), scm.sample(eps, do), atol=1e-8)
    np.testing.assert_allclose(scm.counterfactual(x, {}), x, atol=1e-9)


@models
@given(seed=seeds)
def test_linear_counterfactual_identity(seed: int) -> None:
    """For a single intervention X := s, y' = y + T[X, Y] (s - x_X) (SPEC section 2.3)."""
    scm = random_scm(seed)
    rng = np.random.default_rng(seed + 6)
    x = scm.sample(rng.standard_normal((10, scm.d)))
    t_var = int(rng.integers(0, scm.d))
    s = float(rng.uniform(-10, 10))
    total = scm.total_effects()
    expected = x + np.outer(s - x[:, t_var], total[t_var])
    np.testing.assert_allclose(scm.counterfactual(x, {t_var: s}), expected, atol=1e-8)


@models
@given(seed=seeds)
def test_total_effects_match_interventional_means(seed: int) -> None:
    scm = random_scm(seed)
    j = int(np.random.default_rng(seed + 7).integers(0, scm.d))
    slope = scm.mean({j: 1.0}) - scm.mean({j: 0.0})
    np.testing.assert_allclose(slope, scm.total_effects()[j], atol=1e-9)
    non_desc = set(range(scm.d)) - scm.descendants([j]) - {j}
    for i in non_desc:
        assert abs(slope[i]) < 1e-12
        assert abs(scm.mean({j: 3.0})[i] - scm.mean()[i]) < 1e-9


def test_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="upper triangular"):
        LinearSCM(A=np.array([[0.0, 0.0], [1.0, 0.0]]), c=np.zeros(2), sigma=np.ones(2))
    with pytest.raises(ValueError, match="non-negative"):
        LinearSCM(A=np.zeros((2, 2)), c=np.zeros(2), sigma=np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="finite"):
        LinearSCM(A=np.zeros((1, 1)), c=np.array([np.nan]), sigma=np.ones(1))
    scm = LinearSCM(A=np.zeros((2, 2)), c=np.zeros(2), sigma=np.ones(2))
    with pytest.raises(ValueError, match="unknown variable"):
        scm.mean({5: 1.0})
    with pytest.raises(ValueError, match="finite"):
        scm.mean({0: float("inf")})


def test_parameters_are_read_only() -> None:
    scm = random_scm(0)
    with pytest.raises(ValueError, match="read-only"):
        scm.c[0] = 1.0

# Hypothesis settings: 500 examples by default.
# To increase: HYPOTHESIS_MAX_EXAMPLES=1000 pytest tests/test_scm.py
