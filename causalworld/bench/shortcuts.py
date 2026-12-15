"""Sortnregress and corr_sign shortcut implementations for attack audits."""
"""Order-leak diagnostics for generated worlds (SPEC section 2.7, Part 4).

Each statistic is the fraction of ancestor-descendant pairs (i before j causally) that a
structure-blind ordering puts in the causal order. 0.5 means the ordering carries no information;
values far from 0.5 mean that ordering by that quantity is a shortcut to the causal order.
"""

import numpy as np

from causalworld.core.world import World


def _ancestor_pairs(world: World) -> list[tuple[int, int]]:
    return [(j, i) for j in range(world.d) for i in world.scm.descendants([j])]


def _sortability(world: World, score: np.ndarray) -> float:
    pairs = _ancestor_pairs(world)
    hits = [1.0 if score[j] < score[i] else 0.5 if score[j] == score[i] else 0.0 for j, i in pairs]
    return float(np.mean(hits))


def observational_cov(world: World) -> np.ndarray:
    return world.scm.cov()


def varsortability(world: World) -> float:
    """Reisach et al. (2021): ordering by marginal variance (display units)."""
    return _sortability(world, np.diag(observational_cov(world)))


def r2_sortability(world: World) -> float:
    """Reisach et al. (2023): ordering by R^2 of each variable regressed on all others."""
    cov = observational_cov(world)
    precision = np.linalg.inv(cov)
    r2 = 1.0 - 1.0 / (np.diag(cov) * np.diag(precision))
    return _sortability(world, r2)


def name_sortability(world: World) -> float:
    """Ordering by display name (X1 < X2 < ...)."""
    return _sortability(world, np.array([int(n[1:]) for n in world.names], dtype=float))


def range_sortability(world: World) -> float:
    """Ordering by width of the published range."""
    return _sortability(world, world.hi - world.lo)
