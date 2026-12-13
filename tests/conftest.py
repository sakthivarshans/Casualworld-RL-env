"""Shared pytest fixtures for the CausalWorld test suite."""
from __future__ import annotations
import pytest
from causalworld.episode.engine import CausalWorldEnv

@pytest.fixture()
def env() -> CausalWorldEnv:
    """A fresh CausalWorldEnv reset to seed 0."""
    e = CausalWorldEnv()
    e.reset(seed=0)
    return e
