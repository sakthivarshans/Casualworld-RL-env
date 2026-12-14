"""Graph helpers: shape families (SPEC section 2.7) and identifiable pair states (section 7.2).

Graphs are given as a node count ``d`` and a list of directed edges ``(parent, child)``.
"""

from collections.abc import Iterable, Sequence
from itertools import chain, combinations, product
from typing import Literal

import networkx as nx

Edge = tuple[int, int]
Family = Literal["chain", "fork", "collider", "mediator"]
FAMILIES: tuple[Family, ...] = ("chain", "fork", "collider", "mediator")
TRAIN_FAMILIES: tuple[Family, ...] = ("chain", "fork")
TEST_FAMILIES: tuple[Family, ...] = ("collider", "mediator")

PairState = Literal["none", "forward", "backward", "unoriented"]
"""State of an unordered pair (a, b) with a < b: no edge, a->b, b->a, or adjacent-unoriented."""


def to_digraph(d: int, edges: Iterable[Edge]) -> "nx.DiGraph[int]":
    g: nx.DiGraph[int] = nx.DiGraph()
    g.add_nodes_from(range(d))
    g.add_edges_from(edges)
    return g


def is_weakly_connected(d: int, edges: Iterable[Edge]) -> bool:
    return d == 1 or bool(nx.is_weakly_connected(to_digraph(d, edges)))


def shape_family(d: int, edges: Sequence[Edge]) -> Family:
    """Classify a weakly connected DAG with at least two nodes (SPEC section 2.7, D7)."""
    if d < 2 or not is_weakly_connected(d, edges):
        raise ValueError("shape families are defined for weakly connected DAGs with d >= 2")
    parents: dict[int, set[int]] = {i: set() for i in range(d)}
    out_degree = dict.fromkeys(range(d), 0)
    for j, i in edges:
        parents[i].add(j)
        out_degree[j] += 1
    edge_set = set(edges)
    if all(len(p) <= 1 for p in parents.values()):
        return "chain" if all(o <= 1 for o in out_degree.values()) else "fork"
    for ps in parents.values():
        for j, k in combinations(sorted(ps), 2):
            if (j, k) in edge_set or (k, j) in edge_set:
                return "mediator"
    return "collider"


def _skeleton_vstructures(
    d: int, edges: Iterable[Edge]
) -> tuple[frozenset[frozenset[int]], frozenset[tuple[int, int, int]]]:
    es = list(edges)
    skel = frozenset(frozenset(e) for e in es)
    parents: dict[int, set[int]] = {i: set() for i in range(d)}
    for j, i in es:
        parents[i].add(j)
    vs = set()
    for i, ps in parents.items():
        for j, k in combinations(sorted(ps), 2):
            if frozenset((j, k)) not in skel:
                vs.add((j, i, k))
    return skel, frozenset(vs)


def _cut(edges: Iterable[Edge], targets: Iterable[int]) -> list[Edge]:
    t = set(targets)
    return [(j, i) for j, i in edges if i not in t]


def pair_states(
    d: int, edges: Sequence[Edge], controllable: Iterable[int]
) -> dict[Edge, PairState]:
    """Identifiable state of every unordered pair under interventions on subsets of ``K``.

    ``K`` is ``controllable``.

    Two DAGs are indistinguishable iff for every target set I (subsets of K, including the empty
    set) their post-intervention graphs share skeleton and v-structures (Hauser and Buehlmann
    2012, Thm. 10). Only edges with both endpoints outside K can be ambiguous, so only their
    orientations are enumerated.
    """
    k = sorted(set(controllable))
    true_edges = list(edges)
    ambiguous = [e for e in true_edges if e[0] not in k and e[1] not in k]
    fixed = [e for e in true_edges if e not in ambiguous]
    subsets = list(chain.from_iterable(combinations(k, r) for r in range(len(k) + 1)))
    signature = [_skeleton_vstructures(d, _cut(true_edges, s)) for s in subsets]
    equivalent: list[list[Edge]] = []
    for flips in product((False, True), repeat=len(ambiguous)):
        cand = fixed + [(i, j) if f else (j, i) for (j, i), f in zip(ambiguous, flips, strict=True)]
        if not nx.is_directed_acyclic_graph(to_digraph(d, cand)):
            continue
        if all(
            _skeleton_vstructures(d, _cut(cand, s)) == sig
            for s, sig in zip(subsets, signature, strict=True)
        ):
            equivalent.append(cand)
    states: dict[Edge, PairState] = {}
    for a, b in combinations(range(d), 2):
        seen = set()
        for cand in equivalent:
            cs = set(cand)
            seen.add("forward" if (a, b) in cs else "backward" if (b, a) in cs else "none")
        states[(a, b)] = seen.pop() if len(seen) == 1 else "unoriented"  # type: ignore[assignment]
    return states

def is_dag(edges: list[tuple[int, int]], n: int) -> bool:
    """Return True if the directed graph with *n* nodes and *edges* is acyclic."""
    children: dict[int, list[int]] = {i: [] for i in range(n)}
    for u, v in edges:
        children[u].append(v)
    visited: set[int] = set()
    path: set[int] = set()

    def dfs(node: int) -> bool:
        if node in path:
            return False
        if node in visited:
            return True
        path.add(node)
        for child in children[node]:
            if not dfs(child):
                return False
        path.discard(node)
        visited.add(node)
        return True

    return all(dfs(i) for i in range(n))

# Maximum nodes before topological sort falls back to Kahn's algorithm
TOPO_SORT_LIMIT: int = 50
