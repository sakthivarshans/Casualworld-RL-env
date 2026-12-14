"""LinearAgent: exact linear SCM inference used in internal correctness tests."""
"""Estimated linear SEMs and the statistics the baselines use (pure numpy, no SciPy).

``FittedSEM`` answers every exam question from an estimated graph and coefficients. The
correlational and experimental baselines differ only in how they estimate it.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
import numpy as np

from causalworld.agents.base import Json


def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@dataclass
class FittedSEM:
    names: list[str]
    parents: dict[str, list[str]] = field(default_factory=dict)
    coef: dict[tuple[str, str], float] = field(default_factory=dict)
    intercept: dict[str, float] = field(default_factory=dict)

    def edges(self) -> list[tuple[str, str]]:
        return [(p, c) for c, ps in self.parents.items() for p in ps]

    def order(self) -> list[str]:
        g: nx.DiGraph[str] = nx.DiGraph()
        g.add_nodes_from(self.names)
        g.add_edges_from(self.edges())
        return list(nx.lexicographical_topological_sort(g, key=self.names.index))

    def _f(self, child: str, values: Mapping[str, float]) -> float:
        return self.intercept.get(child, 0.0) + sum(
            self.coef[(p, child)] * values[p] for p in self.parents.get(child, [])
        )

    def mean(self, do: Mapping[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for v in self.order():
            out[v] = float(do[v]) if v in do else self._f(v, out)
        return out

    def counterfactual(
        self, unit: Mapping[str, float], do: Mapping[str, float]
    ) -> dict[str, float]:
        u = {v: unit[v] - self._f(v, unit) for v in self.names}
        out: dict[str, float] = {}
        for v in self.order():
            out[v] = float(do[v]) if v in do else self._f(v, out) + u[v]
        return out

    def answer(self, question: Json) -> Json:
        """An answer action for one exam question."""
        qt, qid = question["type"], question["question_id"]
        if qt == "graph":
            value: object = {"edges": [list(e) for e in self.edges()]}
        elif qt == "predict":
            value = self.mean(question["do"])[question["target"]]
        elif qt == "counterfactual":
            value = self.counterfactual(question["unit"]["values"], question["do"])[
                question["target"]
            ]
        else:
            sign = 1.0 if question["objective"] == "maximize" else -1.0
            feasible = [o for o in question["options"] if o["cost"] <= question["cost_limit"]]
            best = max(feasible, key=lambda o: sign * self.mean(o["do"])[question["target"]])
            value = {"option_id": best["option_id"]}
        return {"type": "answer", "question_id": qid, "value": value}


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray]:
    """Intercept and slopes of y on the columns of x."""
    design = np.column_stack([np.ones(len(y)), x]) if x.size else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(beta[0]), beta[1:]


def fit_on_graph(names: list[str], data: np.ndarray, edges: Sequence[tuple[str, str]]) -> FittedSEM:
    """OLS of every node on its parents in ``edges`` (observational rows, columns = names)."""
    sem = FittedSEM(names=list(names))
    idx = {n: k for k, n in enumerate(names)}
    for child in names:
        ps = [p for p, c in edges if c == child]
        sem.parents[child] = ps
        b0, b = ols(data[:, idx[child]], data[:, [idx[p] for p in ps]])
        sem.intercept[child] = b0
        for p, coef in zip(ps, b, strict=True):
            sem.coef[(p, child)] = float(coef)
    return sem


# ---------------------------------------------------------------------- PC algorithm


def fisher_z_pvalue(corr: np.ndarray, i: int, j: int, cond: Sequence[int], n: int) -> float:
    idx = [i, j, *cond]
    sub = corr[np.ix_(idx, idx)]
    try:
        prec = np.linalg.inv(sub)
    except np.linalg.LinAlgError:
        return 1.0
    r = -prec[0, 1] / math.sqrt(prec[0, 0] * prec[1, 1])
    r = max(-0.999999, min(0.999999, r))
    dof = n - len(cond) - 3
    if dof <= 0:
        return 1.0
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(dof)
    return 2 * normal_sf(abs(z))


def pc_cpdag(
    data: np.ndarray, alpha: float = 0.01
) -> tuple[set[frozenset[int]], set[tuple[int, int]]]:
    """PC (stable skeleton, v-structures, Meek rules 1-3). Returns (undirected, directed) edges."""
    n, d = data.shape
    corr = np.corrcoef(data, rowvar=False)
    adj = {i: set(range(d)) - {i} for i in range(d)}
    sepset: dict[frozenset[int], set[int]] = {}
    level = 0
    while any(len(adj[i]) - 1 >= level for i in range(d)):
        snapshot = {i: set(adj[i]) for i in range(d)}
        for i in range(d):
            for j in sorted(snapshot[i]):
                if j not in adj[i]:
                    continue
                for cond in combinations(sorted(snapshot[i] - {j}), level):
                    if fisher_z_pvalue(corr, i, j, cond, n) > alpha:
                        adj[i].discard(j)
                        adj[j].discard(i)
                        sepset[frozenset((i, j))] = set(cond)
                        break
        level += 1
    directed: set[tuple[int, int]] = set()
    undirected = {frozenset((i, j)) for i in range(d) for j in adj[i] if i < j}
    for k in range(d):
        for i, j in combinations(sorted(adj[k]), 2):
            if j in adj[i]:
                continue
            if k not in sepset.get(frozenset((i, j)), set()):
                for a in (i, j):
                    if frozenset((a, k)) in undirected and (k, a) not in directed:
                        undirected.discard(frozenset((a, k)))
                        directed.add((a, k))
    changed = True
    while changed:
        changed = False
        for e in list(undirected):
            a, b = sorted(e)
            for x, y in ((a, b), (b, a)):
                if e not in undirected:
                    break
                # R1: z -> x - y, z and y non-adjacent  =>  x -> y
                r1 = any((z, x) in directed and z not in adj[y] and z != y for z in range(d))
                # R2: x -> z -> y and x - y  =>  x -> y
                r2 = any((x, z) in directed and (z, y) in directed for z in range(d))
                # R3: x - z1 -> y, x - z2 -> y, z1, z2 non-adjacent  =>  x -> y
                zs = [z for z in range(d) if frozenset((x, z)) in undirected and (z, y) in directed]
                r3 = any(z2 not in adj[z1] for z1, z2 in combinations(zs, 2))
                if r1 or r2 or r3:
                    undirected.discard(e)
                    directed.add((x, y))
                    changed = True
    return undirected, directed


def extend_to_dag(
    d: int,
    undirected: set[frozenset[int]],
    directed: set[tuple[int, int]],
    weight: Mapping[frozenset[int], float],
) -> list[tuple[int, int]]:
    """A DAG from a PC output by a fixed rule: maximum-cardinality-search order on the undirected
    part (ties by index), then removal of the weakest edges until acyclic."""
    numbered: list[int] = []
    rest = set(range(d))
    neigh = {i: {j for e in undirected if i in e for j in e if j != i} for i in range(d)}
    while rest:
        best = max(sorted(rest), key=lambda v: len(neigh[v] & set(numbered)))
        numbered.append(best)
        rest.discard(best)
    rank = {v: k for k, v in enumerate(numbered)}
    edges = set(directed) | {
        (a, b) if rank[a] < rank[b] else (b, a) for a, b in (sorted(e) for e in undirected)
    }
    g: nx.DiGraph[int] = nx.DiGraph(list(edges))
    g.add_nodes_from(range(d))
    while not nx.is_directed_acyclic_graph(g):
        cycle = nx.find_cycle(g)
        weakest = min(cycle, key=lambda e: weight.get(frozenset(e[:2]), 0.0))
        g.remove_edge(weakest[0], weakest[1])
    return sorted((int(a), int(b)) for a, b in g.edges())
