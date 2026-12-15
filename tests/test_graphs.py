"""Shape families and identifiable pair states (SPEC sections 2.7 and 7.2)."""

import itertools

import networkx as nx
import pytest

from causalworld.core.graphs import pair_states, shape_family


@pytest.mark.parametrize(
    ("d", "edges", "family"),
    [
        (3, [(0, 1), (1, 2)], "chain"),
        (3, [(0, 1), (0, 2)], "fork"),
        (3, [(0, 2), (1, 2)], "collider"),
        (3, [(0, 1), (1, 2), (0, 2)], "mediator"),
        (4, [(0, 1), (1, 2), (1, 3)], "fork"),
        (4, [(0, 2), (1, 2), (2, 3)], "collider"),
    ],
)
def test_shape_family_examples(d: int, edges: list[tuple[int, int]], family: str) -> None:
    assert shape_family(d, edges) == family


def all_connected_dags(d: int) -> list[list[tuple[int, int]]]:
    pairs = list(itertools.combinations(range(d), 2))
    out = []
    for perm in itertools.permutations(range(d)):
        for mask in itertools.product((0, 1), repeat=len(pairs)):
            edges = [(perm[a], perm[b]) for (a, b), m in zip(pairs, mask, strict=True) if m]
            g = nx.DiGraph(edges)
            g.add_nodes_from(range(d))
            if nx.is_weakly_connected(g):
                out.append(sorted(edges))
    return [list(e) for e in {tuple(e) for e in out}]


@pytest.mark.parametrize("d", [3, 4])
def test_families_partition_every_connected_dag(d: int) -> None:
    dags = all_connected_dags(d)
    families = {shape_family(d, e) for e in dags}
    assert families == {"chain", "fork", "collider", "mediator"}
    for e in dags:
        parents = {i: [j for j, k in e if k == i] for i in range(d)}
        has_two_parents = any(len(p) >= 2 for p in parents.values())
        assert (shape_family(d, e) in ("collider", "mediator")) == has_two_parents


def test_everything_oriented_when_all_controllable() -> None:
    states = pair_states(3, [(0, 1), (1, 2)], controllable=[0, 1, 2])
    assert states == {(0, 1): "forward", (0, 2): "none", (1, 2): "forward"}


def test_observational_only_gives_cpdag() -> None:
    chain = pair_states(3, [(0, 1), (1, 2)], controllable=[])
    assert chain == {(0, 1): "unoriented", (0, 2): "none", (1, 2): "unoriented"}
    collider = pair_states(3, [(0, 2), (1, 2)], controllable=[])
    assert collider == {(0, 1): "none", (0, 2): "forward", (1, 2): "forward"}


def test_partial_control_orients_incident_edges_and_propagates() -> None:
    # chain 0 -> 1 -> 2 with only node 0 controllable: edge 0-1 is oriented by intervening on 0,
    # and 1-2 then follows (otherwise 0 -> 1 <- 2 would be a new v-structure).
    states = pair_states(3, [(0, 1), (1, 2)], controllable=[0])
    assert states == {(0, 1): "forward", (0, 2): "none", (1, 2): "forward"}
    # fork 1 <- 0 -> 2 with only node 2 controllable: 0-2 oriented, 0-1 remains ambiguous
    states = pair_states(3, [(0, 1), (0, 2)], controllable=[2])
    assert states[(0, 2)] == "forward"
    assert states[(0, 1)] == "unoriented"

def test_is_dag_cycle_detection() -> None:
    from causalworld.core.graphs import is_dag
    assert is_dag([], 3)
    assert is_dag([(0, 1), (1, 2)], 3)
    assert not is_dag([(0, 1), (1, 2), (2, 0)], 3)
