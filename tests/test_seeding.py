"""Seeding: determinism, stream independence and batch-invariance of unit noise (SPEC section 3)."""

import numpy as np
import pytest

from causalworld.core.seeding import DEV_SALT, Stream, stream, unit_noise, world_entropy


def test_entropy_is_deterministic_and_key_sensitive() -> None:
    k = world_entropy("1", DEV_SALT, 7, 1)
    assert k == world_entropy("1", DEV_SALT, 7, 1)
    others = {
        world_entropy("2", DEV_SALT, 7, 1),
        world_entropy("1", "other", 7, 1),
        world_entropy("1", DEV_SALT, 8, 1),
        world_entropy("1", DEV_SALT, 7, 2),
    }
    assert k not in others
    assert len(others) == 4
    assert 0 <= k < 2**256


@pytest.mark.parametrize("bad", [-1, True, 1.5, "3"])
def test_entropy_rejects_bad_seeds(bad: object) -> None:
    with pytest.raises(ValueError, match="seed must be"):
        world_entropy("1", DEV_SALT, bad, 1)  # type: ignore[arg-type]


def test_streams_are_reproducible_and_distinct() -> None:
    k = world_entropy("1", DEV_SALT, 0, 1)
    a = stream(k, Stream.WORLD).standard_normal(5)
    np.testing.assert_array_equal(a, stream(k, Stream.WORLD).standard_normal(5))
    draws = {tuple(stream(k, s).standard_normal(3)) for s in Stream}
    assert len(draws) == len(Stream)


def test_unit_noise_does_not_depend_on_batching() -> None:
    k = world_entropy("1", DEV_SALT, 3, 1)
    whole = unit_noise(k, Stream.UNITS, range(10), 4)
    parts = np.vstack(
        [unit_noise(k, Stream.UNITS, range(5), 4), unit_noise(k, Stream.UNITS, range(5, 10), 4)]
    )
    np.testing.assert_array_equal(whole, parts)
    shuffled = unit_noise(k, Stream.UNITS, [7, 2], 4)
    np.testing.assert_array_equal(shuffled, whole[[7, 2]])
    assert not np.array_equal(whole[0], unit_noise(k, Stream.EXAM_UNITS, [0], 4)[0])


def test_golden_fingerprint() -> None:
    """Fails if numpy's PCG64 or normal sampler changes (SPEC section 3.3): bump WORLD_VERSION."""
    k = world_entropy("1", DEV_SALT, 0, 1)
    got = unit_noise(k, Stream.UNITS, [0], 3)[0]
    np.testing.assert_allclose(got, GOLDEN, rtol=0, atol=1e-12)


# Recorded with numpy 2.5.5 on 2026-12-12.
GOLDEN = np.array([0.39886797456866596, 0.8632270254379771, -0.4182768477896487])

def test_world_version_is_a_string() -> None:
    from causalworld.core.seeding import WORLD_VERSION
    assert isinstance(WORLD_VERSION, str)
    assert len(WORLD_VERSION) > 0

def test_different_streams_give_different_values() -> None:
    from causalworld.core.seeding import make_rng, Stream
    r1 = make_rng("test", 0, Stream.WORLD)
    r2 = make_rng("test", 0, Stream.UNITS)
    v1 = int(r1.integers(0, 1_000_000))
    v2 = int(r2.integers(0, 1_000_000))
    assert v1 != v2, "streams must produce independent random sequences"
