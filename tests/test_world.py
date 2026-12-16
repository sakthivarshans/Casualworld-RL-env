"""Part 4: L1 world generator. 10,000 valid worlds, and no order shortcut (SPEC section 2.7)."""

from collections import Counter

import numpy as np
import pytest

from causalworld.bench import shortcuts
from causalworld.core.graphs import FAMILIES, is_weakly_connected, shape_family
from causalworld.core.world import (
    MIN_EDGE_BETA,
    MIN_TOTAL_EFFECT,
    World,
    generate_world,
    round_sig,
)

N_WORLDS = 10_000


@pytest.fixture(scope="module")
def worlds() -> list[World]:
    return [generate_world(seed) for seed in range(N_WORLDS)]


def check_valid(w: World) -> None:
    d = w.d
    assert 3 <= d <= 5
    edges = w.edges()
    assert is_weakly_connected(d, edges)
    assert len(edges) >= d - 1
    assert shape_family(d, edges) == w.family
    nz = w.beta != 0
    assert np.array_equal(nz, w.scm.A != 0)
    assert np.all(np.abs(w.beta[nz]) >= MIN_EDGE_BETA)
    total = np.linalg.inv(np.eye(d) - w.beta)
    for j in range(d):
        for i in w.scm.descendants([j]):
            assert abs(total[j, i]) >= MIN_TOTAL_EFFECT
    # standardised SEM: unit variance in Z units, i.e. variance tau^2 in display units
    np.testing.assert_allclose(np.diag(w.scm.cov()), w.tau**2, rtol=1e-9)
    np.testing.assert_allclose(w.scm.mean(), w.mu, atol=1e-9)
    assert np.all(w.lo < w.mu)
    assert np.all(w.mu < w.hi)
    assert np.array_equal(w.lo, round_sig(w.lo))
    assert np.array_equal(w.hi, round_sig(w.hi))
    assert sorted(w.names) == sorted(f"X{k + 1}" for k in range(d))
    for position, topo in enumerate(w.display_order):
        assert w.names[topo] == f"X{position + 1}"
    assert w.controllable.all()
    assert not w.intervention_cost.any()


def test_ten_thousand_valid_worlds(worlds: list[World]) -> None:
    for w in worlds:
        check_valid(w)
    fams = Counter(w.family for w in worlds)
    assert set(fams) == set(FAMILIES)
    assert min(fams.values()) > 0.15 * N_WORLDS
    assert set(Counter(w.d for w in worlds)) == {3, 4, 5}


def test_worlds_are_deterministic_and_distinct() -> None:
    a, b = generate_world(42), generate_world(42)
    np.testing.assert_array_equal(a.scm.A, b.scm.A)
    np.testing.assert_array_equal(a.lo, b.lo)
    assert a.names == b.names
    c = generate_world(42, salt="another-salt")
    assert not (c.d == a.d and np.array_equal(c.scm.A, a.scm.A))


@pytest.mark.parametrize("family", FAMILIES)
def test_family_can_be_fixed(family: str) -> None:
    for seed in range(200):
        w = generate_world(seed, family=family)  # type: ignore[arg-type]
        assert w.family == family
        check_valid(w)


@pytest.mark.parametrize(
    "statistic",
    [shortcuts.varsortability, shortcuts.name_sortability, shortcuts.range_sortability],
    ids=lambda f: f.__name__,
)
def test_order_shortcuts_carry_no_information(worlds: list[World], statistic: object) -> None:
    values = np.array([statistic(w) for w in worlds])  # type: ignore[operator]
    assert abs(values.mean() - 0.5) < 0.03, values.mean()


def test_root_display_position_is_uniform(worlds: list[World]) -> None:
    """The first variable in topological order is equally likely to be shown at any position."""
    for d in (3, 4, 5):
        positions = [w.display_order.index(0) for w in worlds if w.d == d]
        freq = np.bincount(positions, minlength=d) / len(positions)
        assert np.all(np.abs(freq - 1 / d) < 0.03), freq


def test_r2_sortability_is_structural_not_scale(worlds: list[World]) -> None:
    """R^2-sortability tracks Markov-blanket size, set by the shape family (SPEC 2.7 note).

    Chains are symmetric, so their R^2 ordering carries no information. Forks and colliders
    deviate in opposite directions, so an R^2 heuristic learnt on training forks is wrong on
    test colliders. This test pins that behaviour so a generator change cannot alter it unseen.
    """
    by_family = {
        f: np.mean([shortcuts.r2_sortability(w) for w in worlds if w.family == f]) for f in FAMILIES
    }
    assert abs(by_family["chain"] - 0.5) < 0.03
    assert by_family["fork"] < 0.3 < 0.6 < by_family["collider"]


def test_rejects_unspecified_levels_and_families() -> None:
    with pytest.raises(NotImplementedError):
        generate_world(0, level=2)
    with pytest.raises(ValueError, match="unknown family"):
        generate_world(0, family="spiral")  # type: ignore[arg-type]


def test_round_sig() -> None:
    np.testing.assert_array_equal(
        round_sig(np.array([123456789.0, 0.000123456789, 0.0, -2.5])),
        np.array([123457000.0, 0.000123457, 0.0, -2.5]),
    )

def test_validate_variable_names_raises_on_duplicate() -> None:
    import pytest
    from causalworld.core.world import validate_variable_names
    with pytest.raises(ValueError, match="Duplicate"):
        validate_variable_names(["X1", "X1", "X2"])
    validate_variable_names(["X1", "X2", "X3"])

def test_world_n_variables_matches_scm() -> None:
    from causalworld.core.world import generate_world
    from causalworld.core.seeding import make_rng, Stream
    rng = make_rng("test", 42, Stream.WORLD)
    w = generate_world(rng, 4)
    assert w.n_variables == w.scm.d
