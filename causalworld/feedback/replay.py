# Noise reuse: counterfactuals and replays use the same noise (SPEC §3).
"""Replay module: settling design, rerun, placebo and reanalysis (SPEC §9.3)."""
"""Replays (arm E) and placebo replays (arm F), SPEC section 9.3.

The settling design is a function of public information only: the claim's variable names and
kind, the question's own values, and the variable ranges given at reset. ``settling_design``
takes exactly those arguments, so it cannot depend on the hidden structure.

A rerun evaluates the agent's own unit ids under the design with
``CausalWorldEnv.evaluate_units``, the function the engine itself uses, so the replay is exactly
what the environment would have returned for those units (tested bit-for-bit).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from causalworld.core.seeding import Stream, stream
from causalworld.core.world import World, round_sig
from causalworld.episode.engine import BatchRecord, CausalWorldEnv
from causalworld.episode.schemas import Batch, CostSpec, UnitRecord
from causalworld.feedback.claims import Claim, Classification, Contrast
from causalworld.feedback.schemas import Comparison, ComparisonGroup, MistakeType, ReplayPanel

MIN_REPLAY_UNITS = 4
Ranges = Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class Replay:
    panel: ReplayPanel
    cost_matched: bool | None
    """None for a reanalysis (no new units)."""
    variable: str
    """The variable the replay varies: X for arm E, W (or X for a reanalysis) for arm F."""


def public_ranges(world: World) -> dict[str, tuple[float, float]]:
    return {world.names[t]: (float(world.lo[t]), float(world.hi[t])) for t in range(world.d)}


def midpoint(lo: float, hi: float) -> float:
    return float(round_sig(np.array([(lo + hi) / 2]))[0])


def settling_design(
    x: str,
    y: str,
    kind: str,
    z: Mapping[str, float | None],
    controllable: list[str],
    ranges: Ranges,
) -> tuple[dict[str, float], dict[str, float]]:
    """(high arm, low arm). Direct: X at hi vs lo, every other controllable variable except Y at
    its midpoint. Total: X at hi vs lo, Z at the question's values (midpoint if unspecified)."""
    held: dict[str, float] = {}
    if kind == "direct":
        for v in controllable:
            if v not in (x, y):
                held[v] = midpoint(*ranges[v])
    else:
        for v, val in z.items():
            held[v] = val if val is not None else midpoint(*ranges[v])
    lo, hi = ranges[x]
    return {x: hi, **held}, {x: lo, **held}


def _ordered_do(world: World, do: Mapping[str, float]) -> dict[str, float]:
    return {world.names[t]: do[world.names[t]] for t in world.display_order if world.names[t] in do}


def _batch(
    world: World, batch_id: str, do: Mapping[str, float], ids: list[int], cost: float
) -> Batch:
    do_topo = {world.index(k): v for k, v in do.items()}
    values = CausalWorldEnv.evaluate_units(world, tuple(ids), do_topo)
    units = [
        UnitRecord(
            unit_id=f"u{u}",
            values={world.names[t]: float(row[t]) for t in world.display_order},
        )
        for u, row in zip(ids, values, strict=True)
    ]
    return Batch(
        batch_id=batch_id,
        kind="experiment" if do else "observe",
        do=_ordered_do(world, do),
        n=len(ids),
        cost=cost,
        units=units,
    )


def reference_batches(c: Classification, batches: list[BatchRecord]) -> list[BatchRecord]:
    """The agent's batches a rerun is matched to (SPEC 9.3)."""
    assert c.claim is not None
    if c.mistake in (MistakeType.UNDERPOWERED, MistakeType.UNRESOLVED) and c.contrasts:
        best = max(c.contrasts, key=lambda k: k.power)
        return [best.a, best.b]
    pool = batches
    if c.mistake == MistakeType.UNCONTROLLED:
        pool = [r for r in batches if c.claim.x in r.batch.do]
    if not pool:
        return []
    return [max(pool, key=lambda r: (r.batch.n, -r.step))]


def _unit_ids(refs: list[BatchRecord], batches: list[BatchRecord], m: int) -> list[int]:
    ids = [u for r in refs for u in r.unit_indices]
    for r in batches:  # top up from the agent's other units, then fresh ones, if needed
        if len(ids) >= m:
            break
        ids += [u for u in r.unit_indices if u not in ids]
    nxt = max((u for r in batches for u in r.unit_indices), default=-1) + 1
    while len(ids) < m:
        ids.append(nxt)
        nxt += 1
    return ids[:m]


def rerun(
    world: World,
    c: Classification,
    batches: list[BatchRecord],
    costs: CostSpec,
    variable: str | None = None,
) -> Replay:
    """The agent's own units under the settling design for ``variable`` (default: X)."""
    claim = c.claim
    assert claim is not None
    x = variable or claim.x
    ctrl = [world.names[t] for t in world.display_order if world.controllable[t]]
    z = {k: v for k, v in claim.z.items() if k != x}
    hi_do, lo_do = settling_design(x, claim.y, claim.kind, z, ctrl, public_ranges(world))
    per_unit = costs.experiment_per_unit + sum(
        float(world.intervention_cost[world.index(k)]) for k in hi_do
    )
    refs = reference_batches(c, batches)
    budget = sum(r.batch.cost for r in refs)
    m = math.floor(budget / per_unit + 1e-9)
    matched = m >= MIN_REPLAY_UNITS
    m = max(m, MIN_REPLAY_UNITS)
    ids = _unit_ids(refs, batches, m)
    hi_ids, lo_ids = ids[0::2], ids[1::2]
    panel = ReplayPanel(
        kind="rerun",
        question_id=claim.question_id,
        agent_batches=[r.batch for r in refs],
        replay_batches=[
            _batch(world, "r1", hi_do, hi_ids, per_unit * len(hi_ids)),
            _batch(world, "r2", lo_do, lo_ids, per_unit * len(lo_ids)),
        ],
        comparison=None,
    )
    return Replay(panel, matched, x)


def _group(label: str, rec: BatchRecord, y: str, values: np.ndarray) -> ComparisonGroup:
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return ComparisonGroup(
        label=label, do=dict(rec.batch.do), n=len(values), mean=float(values.mean()), sd=sd
    )


def _y(rec: BatchRecord, y: str) -> np.ndarray:
    return np.array([u.values[y] for u in rec.batch.units], dtype=float)


def _comparison(y: str, g1: ComparisonGroup, g2: ComparisonGroup) -> Comparison:
    se = math.sqrt(g1.sd**2 / g1.n + g2.sd**2 / g2.n)
    return Comparison(target=y, groups=[g1, g2], difference=g1.mean - g2.mean, standard_error=se)


def reanalysis(c: Classification) -> Replay:
    """The agent's own best qualifying contrast, computed for it (misread)."""
    claim = c.claim
    assert claim is not None
    assert c.contrasts
    best: Contrast = max(c.contrasts, key=lambda k: k.power)
    ga = _group(best.a.batch.batch_id, best.a, claim.y, _y(best.a, claim.y))
    gb = _group(best.b.batch.batch_id, best.b, claim.y, _y(best.b, claim.y))
    panel = ReplayPanel(
        kind="reanalysis",
        question_id=claim.question_id,
        agent_batches=[best.a.batch, best.b.batch],
        replay_batches=[],
        comparison=_comparison(claim.y, ga, gb),
    )
    return Replay(panel, None, claim.x)


def placebo_reanalysis(world: World, c: Classification) -> Replay:
    """Same format as ``reanalysis`` (the same two agent batches, groups labelled by batch id),
    irrelevant content: the comparison is made on V, a variable X does not affect (not Y, set in
    neither batch), drawn on the feedback stream. If no such V exists, the larger batch is split
    in halves instead; that panel is then labelled differently, and the fallback is reported by
    ``Replay.variable == ""``."""
    claim = c.claim
    assert claim is not None
    assert c.contrasts
    best = max(c.contrasts, key=lambda k: k.power)
    tx = world.index(claim.x)
    desc = world.scm.descendants({tx})
    pool = [
        world.names[t]
        for t in world.display_order
        if t != tx
        and t not in desc
        and world.names[t] != claim.y
        and world.names[t] not in best.a.batch.do
        and world.names[t] not in best.b.batch.do
    ]
    if pool:
        rng = stream(world.entropy, Stream.FEEDBACK, 1000 + claim.question_index)
        v = pool[int(rng.integers(len(pool)))]
        ga = _group(best.a.batch.batch_id, best.a, v, _y(best.a, v))
        gb = _group(best.b.batch.batch_id, best.b, v, _y(best.b, v))
        panel = ReplayPanel(
            kind="reanalysis",
            question_id=claim.question_id,
            agent_batches=[best.a.batch, best.b.batch],
            replay_batches=[],
            comparison=_comparison(v, ga, gb),
        )
        return Replay(panel, None, v)
    rec = max((best.a, best.b), key=lambda r: r.batch.n)
    ys = _y(rec, claim.y)
    if len(ys) < 2:
        ys = np.concatenate([ys, ys])
    h = len(ys) // 2
    g1 = _group(f"{rec.batch.batch_id} first half", rec, claim.y, ys[:h])
    g2 = _group(f"{rec.batch.batch_id} second half", rec, claim.y, ys[h:])
    panel = ReplayPanel(
        kind="reanalysis",
        question_id=claim.question_id,
        agent_batches=[rec.batch],
        replay_batches=[],
        comparison=_comparison(claim.y, g1, g2),
    )
    return Replay(panel, None, "")


def placebo_variable(world: World, claim: Claim) -> str | None:
    """W: a controllable non-ancestor of Y, not X and not in Z, drawn on the feedback stream."""
    ty = world.index(claim.y)
    ancestors = world.scm.ancestors(ty)
    pool = [
        world.names[t]
        for t in world.display_order
        if world.controllable[t]
        and t != ty
        and t not in ancestors
        and world.names[t] != claim.x
        and world.names[t] not in claim.z
    ]
    if not pool:
        return None
    rng = stream(world.entropy, Stream.FEEDBACK, claim.question_index)
    return pool[int(rng.integers(len(pool)))]


def observational_rerun(
    world: World, c: Classification, batches: list[BatchRecord], costs: CostSpec
) -> Replay:
    """Placebo fallback when no W exists: the same unit count, observed with Z held."""
    claim = c.claim
    assert claim is not None
    real = rerun(world, c, batches, costs)
    held = {k: v for k, v in claim.z.items() if v is not None}
    per_unit = costs.experiment_per_unit if held else costs.observe_per_unit
    hi_ids = [int(u.unit_id[1:]) for u in real.panel.replay_batches[0].units]
    lo_ids = [int(u.unit_id[1:]) for u in real.panel.replay_batches[1].units]
    panel = real.panel.model_copy(
        update={
            "replay_batches": [
                _batch(world, "r1", held, hi_ids, per_unit * len(hi_ids)),
                _batch(world, "r2", held, lo_ids, per_unit * len(lo_ids)),
            ]
        }
    )
    return Replay(panel, real.cost_matched, "")


def replay_for(
    world: World,
    c: Classification,
    batches: list[BatchRecord],
    costs: CostSpec,
    placebo: bool,
) -> Replay | None:
    """The arm E (``placebo=False``) or arm F panel for a classification, or None if no mistake."""
    if c.claim is None or c.mistake == MistakeType.NO_IMPORTANT_MISTAKE:
        return None
    if c.mistake == MistakeType.MISREAD:
        return placebo_reanalysis(world, c) if placebo else reanalysis(c)
    if not placebo:
        return rerun(world, c, batches, costs)
    w = placebo_variable(world, c.claim)
    if w is None:
        return observational_rerun(world, c, batches, costs)
    return rerun(world, c, batches, costs, variable=w)
