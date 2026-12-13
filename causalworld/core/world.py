"""World generation, L1 (docs/SPEC.md sections 2.4 and 2.7).

A ``World`` is the complete hidden truth of an episode: the SCM in topological index order, the
display permutation and names, the variable ranges and the shape family. It never leaves the
engine. Agents see only what ``causalworld.episode`` chooses to show.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from causalworld.core.graphs import FAMILIES, Edge, Family, is_weakly_connected, shape_family
from causalworld.core.scm import LinearSCM
from causalworld.core.seeding import DEV_SALT, WORLD_VERSION, Stream, stream, world_entropy

# Generator parameters (SPEC section 2.4). Changing any of them changes worlds: bump WORLD_VERSION.
L1_SIZES = (3, 4, 5)
WEIGHT_RANGE = (0.5, 1.5)
RHO_RANGE = (0.25, 0.75)
MU_RANGE = (-10.0, 10.0)
LOG_TAU_RANGE = (np.log(0.5), np.log(5.0))
RANGE_HALF_WIDTH = (2.0, 4.0)
MIN_EDGE_BETA = 0.15
MIN_TOTAL_EFFECT = 0.10
MAX_TRIES = 10_000


def round_sig(x: float | np.ndarray, sig: int = 6) -> np.ndarray:
    """Round to ``sig`` significant figures (SPEC section 2.1: all reported values)."""
    a = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        mag = np.where(a == 0, 0, np.floor(np.log10(np.abs(np.where(a == 0, 1, a)))))
    factor = 10.0 ** (sig - 1 - mag)
    return np.round(a * factor) / factor


@dataclass(frozen=True, eq=False)
class World:
    version: str
    seed: int
    level: int
    entropy: int
    family: Family
    scm: LinearSCM
    beta: np.ndarray
    """Standardised coefficients (Z units), topological index order."""
    mu: np.ndarray
    tau: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    controllable: np.ndarray
    intervention_cost: np.ndarray
    display_order: tuple[int, ...]
    """``display_order[p]`` is the topological index of the variable shown at position ``p``."""
    names: tuple[str, ...]
    """``names[i]`` is the display name of topological variable ``i``."""

    @property
    def d(self) -> int:
        return self.scm.d

    def index(self, name: str) -> int:
        return self.names.index(name)

    def edges(self) -> list[Edge]:
        return self.scm.edges()

    def named_edges(self) -> list[tuple[str, str]]:
        return [(self.names[j], self.names[i]) for j, i in self.edges()]


def _draw_dag(rng: np.random.Generator, d: int, family: Family) -> list[Edge]:
    """A DAG on 0..d-1 whose index order is topological (SPEC section 2.4, step 1)."""
    for _ in range(MAX_TRIES):
        if family == "chain":
            edges = [(i, i + 1) for i in range(d - 1)]
        elif family == "fork":
            edges = [(int(rng.integers(0, i)), i) for i in range(1, d)]
        else:
            mask = np.triu(rng.uniform(size=(d, d)) < 0.5, k=1)
            edges = [(int(j), int(i)) for j, i in zip(*np.nonzero(mask), strict=True)]
        if is_weakly_connected(d, edges) and shape_family(d, edges) == family:
            return edges
    raise RuntimeError(f"could not draw a {family} DAG on {d} nodes")


def _standardised_sem(
    rng: np.random.Generator, d: int, edges: Sequence[Edge]
) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients beta and explained fractions rho giving Var(Z_i) = 1 (SPEC 2.4, step 2)."""
    beta = np.zeros((d, d))
    rho = np.zeros(d)
    sigma_z = np.eye(d)
    parents = {i: [j for j, k in edges if k == i] for i in range(d)}
    for i in range(d):
        ps = parents[i]
        if ps:
            w = rng.choice([-1.0, 1.0], size=len(ps)) * rng.uniform(*WEIGHT_RANGE, size=len(ps))
            rho[i] = rng.uniform(*RHO_RANGE)
            signal_var = float(w @ sigma_z[np.ix_(ps, ps)] @ w)
            beta[ps, i] = w * np.sqrt(rho[i] / signal_var)
        for j in range(i):
            sigma_z[i, j] = sigma_z[j, i] = float(beta[ps, i] @ sigma_z[ps, j]) if ps else 0.0
    return beta, rho


def _faithful(beta: np.ndarray) -> bool:
    d = beta.shape[0]
    if np.any((beta != 0) & (np.abs(beta) < MIN_EDGE_BETA)):
        return False
    total = np.linalg.inv(np.eye(d) - beta)
    reach = np.linalg.matrix_power((beta != 0).astype(int) + np.eye(d, dtype=int), d) > 0
    np.fill_diagonal(reach, False)
    return bool(np.all(np.abs(total[reach]) >= MIN_TOTAL_EFFECT))


def generate_world(
    seed: int,
    level: int = 1,
    *,
    salt: str = DEV_SALT,
    family: Family | None = None,
    version: str = WORLD_VERSION,
) -> World:
    """Generate the world for a key (SPEC sections 2.4 and 3). Deterministic in its arguments.

    ``family`` restricts the shape family. Training and test splits pass it explicitly. Note
    that the family is part of what is generated, so the same seed under different families
    gives unrelated worlds.
    """
    if level != 1:
        raise NotImplementedError("only L1 is specified so far (L2/L3 are provisional, Part 12)")
    if family is not None and family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    entropy = world_entropy(version, salt, seed, level)
    rng = stream(entropy, Stream.WORLD, FAMILIES.index(family) + 1 if family else 0)
    for _ in range(MAX_TRIES):
        d = int(rng.choice(L1_SIZES))
        fam: Family = family or FAMILIES[int(rng.integers(len(FAMILIES)))]
        edges = _draw_dag(rng, d, fam)
        beta, rho = _standardised_sem(rng, d, edges)
        if not _faithful(beta):
            continue
        break
    else:  # pragma: no cover - would indicate broken generator parameters
        raise RuntimeError("no valid world found")

    mu = rng.uniform(*MU_RANGE, size=d)
    tau = np.exp(rng.uniform(*LOG_TAU_RANGE, size=d))
    a = (beta * tau[None, :]) / tau[:, None]
    c = mu - a.T @ mu
    sigma = tau * np.sqrt(1.0 - rho)
    lo = round_sig(mu - rng.uniform(*RANGE_HALF_WIDTH, size=d) * tau)
    hi = round_sig(mu + rng.uniform(*RANGE_HALF_WIDTH, size=d) * tau)
    order = tuple(int(i) for i in rng.permutation(d))
    names = [""] * d
    for position, topo in enumerate(order):
        names[topo] = f"X{position + 1}"
    return World(
        version=version,
        seed=seed,
        level=level,
        entropy=entropy,
        family=fam,
        scm=LinearSCM(A=a, c=c, sigma=sigma),
        beta=beta,
        mu=mu,
        tau=tau,
        lo=lo,
        hi=hi,
        controllable=np.ones(d, dtype=bool),
        intervention_cost=np.zeros(d),
        display_order=order,
        names=tuple(names),
    )

def validate_variable_names(names: list[str]) -> None:
    """Raise ValueError if any name is duplicated or empty."""
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate variable names: {names}")
    for n in names:
        if not n:
            raise ValueError("Variable names must be non-empty strings")
