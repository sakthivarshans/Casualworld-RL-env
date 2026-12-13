"""Linear additive-noise structural causal model (docs/SPEC.md sections 2.1-2.3).

Variables are indexed ``0..d-1`` in a topological order, so the coefficient matrix ``A`` is
strictly upper triangular: ``A[j, i]`` is the coefficient of parent ``j`` in the equation for
``i``. The equations are

    X_i = c_i + sum_j A[j, i] X_j + sigma_i * eps_i.

The display permutation and names live in the world (``causalworld.core.world``). This module
knows nothing about them, and nothing here is ever sent to an agent.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

Intervention = Mapping[int, float]
"""Hard intervention: variable index -> value it is set to."""


@dataclass(frozen=True, eq=False)
class LinearSCM:
    A: np.ndarray
    c: np.ndarray
    sigma: np.ndarray
    _desc: tuple[frozenset[int], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        a = np.asarray(self.A, dtype=float)
        c = np.asarray(self.c, dtype=float)
        s = np.asarray(self.sigma, dtype=float)
        d = c.shape[0]
        if a.shape != (d, d) or s.shape != (d,) or c.ndim != 1:
            raise ValueError("A must be (d, d), c and sigma must be (d,)")
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(c)) or not np.all(np.isfinite(s)):
            raise ValueError("parameters must be finite")
        if np.any(np.tril(a) != 0):
            raise ValueError("A must be strictly upper triangular (topological index order)")
        if np.any(s < 0):
            raise ValueError("sigma must be non-negative")
        for name, value in (("A", a), ("c", c), ("sigma", s)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        desc: list[frozenset[int]] = []
        for i in range(d):
            children = np.flatnonzero(a[i])
            reach: set[int] = set()
            stack: list[int] = [int(k) for k in children]
            while stack:
                j = int(stack.pop())
                if j not in reach:
                    reach.add(j)
                    stack.extend(int(k) for k in np.flatnonzero(a[j]))
            desc.append(frozenset(reach))
        object.__setattr__(self, "_desc", tuple(desc))

    # ------------------------------------------------------------------ structure

    @property
    def d(self) -> int:
        return int(self.c.shape[0])

    def parents(self, i: int) -> list[int]:
        return [int(j) for j in np.flatnonzero(self.A[:, i])]

    def edges(self) -> list[tuple[int, int]]:
        js, is_ = np.nonzero(self.A)
        return [(int(j), int(i)) for j, i in zip(js, is_, strict=True)]

    def descendants(self, nodes: Iterable[int]) -> frozenset[int]:
        """Strict descendants of a set of nodes (the nodes themselves excluded unless reached)."""
        out: set[int] = set()
        for n in nodes:
            out |= self._desc[n]
        return frozenset(out)

    def ancestors(self, node: int) -> frozenset[int]:
        return frozenset(j for j in range(self.d) if node in self._desc[j])

    def total_effects(self) -> np.ndarray:
        """``T[j, i]`` is the total effect of ``X_j`` on ``X_i`` (sum over directed paths)."""
        return np.linalg.inv(np.eye(self.d) - self.A)

    # ------------------------------------------------------------- interventions

    def _check_do(self, do: Intervention | None) -> dict[int, float]:
        out: dict[int, float] = {}
        for k, v in (do or {}).items():
            if not 0 <= int(k) < self.d:
                raise ValueError(f"intervention on unknown variable index {k}")
            if not np.isfinite(v):
                raise ValueError("intervention values must be finite")
            out[int(k)] = float(v)
        return out

    def _cut(self, do: Mapping[int, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = self.A.copy()
        c = self.c.copy()
        s = self.sigma.copy()
        for i, v in do.items():
            a[:, i] = 0.0
            c[i] = v
            s[i] = 0.0
        return a, c, s

    def sample(self, eps: np.ndarray, do: Intervention | None = None) -> np.ndarray:
        """Evaluate the equations for noise ``eps`` of shape (n, d) under a hard intervention."""
        e = np.atleast_2d(np.asarray(eps, dtype=float))
        if e.shape[1] != self.d:
            raise ValueError(f"eps must have {self.d} columns")
        dd = self._check_do(do)
        x = np.empty_like(e)
        for i in range(self.d):
            if i in dd:
                x[:, i] = dd[i]
            else:
                x[:, i] = self.c[i] + x[:, :i] @ self.A[:i, i] + self.sigma[i] * e[:, i]
        return x

    def mean(self, do: Intervention | None = None) -> np.ndarray:
        """Closed-form E[X | do]: (I - A_S^T)^{-1} c_S (SPEC section 2.2)."""
        a, c, _ = self._cut(self._check_do(do))
        return np.linalg.solve(np.eye(self.d) - a.T, c)

    def cov(self, do: Intervention | None = None) -> np.ndarray:
        """Closed-form Cov[X | do]: (I - A_S^T)^{-1} D_S^2 (I - A_S^T)^{-T}."""
        a, _, s = self._cut(self._check_do(do))
        m = np.linalg.inv(np.eye(self.d) - a.T)
        return m @ np.diag(s**2) @ m.T

    # ------------------------------------------------------------- counterfactuals

    def abduct(self, x: np.ndarray) -> np.ndarray:
        """Total exogenous terms u_i = x_i - c_i - sum_j A[j,i] x_j for fully observed units."""
        xx = np.atleast_2d(np.asarray(x, dtype=float))
        if xx.shape[1] != self.d:
            raise ValueError(f"x must have {self.d} columns")
        return np.asarray(xx - self.c - xx @ self.A)

    def counterfactual(self, x: np.ndarray, do: Intervention | None = None) -> np.ndarray:
        """Abduction, action, prediction (SPEC section 2.3) for each row of ``x``."""
        u = self.abduct(x)
        dd = self._check_do(do)
        out = np.empty_like(u)
        for i in range(self.d):
            if i in dd:
                out[:, i] = dd[i]
            else:
                out[:, i] = self.c[i] + out[:, :i] @ self.A[:i, i] + u[:, i]
        return out

# Upper bound on abduction iterations for counterfactual computation
_MAX_CF_ITERS: int = 1_000
