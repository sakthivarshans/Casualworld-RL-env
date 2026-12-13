"""Reproducible randomness (docs/SPEC.md section 3).

A world is identified by (version, salt, seed, level). These are hashed into a 256-bit entropy
value ``K``, and every random quantity is drawn from a named stream derived from ``K`` with a
``SeedSequence`` spawn key. Streams are independent, so drawing more exam questions never changes
the world, and drawing unit ``u`` never depends on how units were grouped into batches.
"""

import hashlib
import json
from collections.abc import Sequence
from enum import IntEnum

import numpy as np

WORLD_VERSION = "1"  # bump when world-generation algorithm changes (invalidates all worlds)
"""Version of the world generator. Bump it whenever the worlds generated for a key change."""

DEV_SALT = "causalworld-dev-v0"
"""Public development salt. Study and evaluation worlds must use a secret salt (SPEC D11)."""


class Stream(IntEnum):
    WORLD = 1
    UNITS = 2
    READINGS = 3
    EXAM = 4
    EXAM_UNITS = 5
    REFERENCE = 6
    NAMES = 7
    FEEDBACK = 8


def world_entropy(version: str, salt: str, seed: int, level: int) -> int:
    """Hash a world key into the 256-bit entropy ``K``."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    payload = json.dumps(
        {"level": level, "salt": salt, "seed": seed, "version": version},
        sort_keys=True,
        separators=(",", ":"),
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")


def stream(entropy: int, which: Stream, *index: int) -> np.random.Generator:
    """An independent generator for stream ``which``, optionally indexed (e.g. by unit)."""
    if any(i < 0 for i in index):
        raise ValueError("stream indices must be non-negative")
    ss = np.random.SeedSequence(entropy=entropy, spawn_key=(int(which), *index))
    return np.random.Generator(np.random.PCG64(ss))


def unit_noise(entropy: int, which: Stream, units: Sequence[int], width: int) -> np.ndarray:
    """Standard-normal noise for each unit index, shape (len(units), width).

    Row ``k`` depends only on ``(entropy, which, units[k])``, so a unit has the same noise
    whichever batch it appears in. This is what makes replays exact (SPEC section 3.4).
    """
    out = np.empty((len(units), width))
    for k, u in enumerate(units):
        out[k] = stream(entropy, which, int(u)).standard_normal(width)
    return out
