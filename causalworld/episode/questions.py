"""Exam generation and ground truth (docs/SPEC.md section 6).

Questions are a pure function of the world and the ``exam`` stream. They never depend on the
trajectory (D3). Each question is paired with a ``Truth`` record that stays inside the engine and
the harness.
"""

from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal

import numpy as np

from causalworld.core.graphs import PairState, pair_states
from causalworld.core.seeding import Stream, stream, unit_noise
from causalworld.core.world import World, round_sig
from causalworld.episode.schemas import (
    CounterfactualQuestion,
    DecideOption,
    DecideQuestion,
    ExamPlan,
    GraphQuestion,
    PredictQuestion,
    UnitRecord,
)

ExamQuestion = GraphQuestion | PredictQuestion | CounterfactualQuestion | DecideQuestion

DESCENDANT_SHARE = 0.75
GAP_NUMERIC = 0.05
GAP_DECIDE = 0.10
GAP_GRAPH = 0.05
N_DECIDE_OPTIONS = 5
N_FEASIBLE = 3
DECIDE_COSTS = (1.0, 2.0, 3.0)
RANDOM_F1_DRAWS = 4096
MAX_DRAWS = 1000


@dataclass(frozen=True)
class Truth:
    """Harness-only ground truth for one question."""

    question_id: str
    question_type: Literal["graph", "predict", "counterfactual", "decide"]
    scale: float
    """Observational sd of the target, s_Y (1.0 for graph questions)."""
    random_reference: float
    """r_q: the random baseline's expected error, regret or F1 (SPEC section 7)."""
    value: float | None = None
    """y* for predict and counterfactual."""
    utilities: dict[str, float] = field(default_factory=dict)
    """Decide: U(o) in s_Y units for every option (sign already applied for minimize)."""
    feasible: tuple[str, ...] = ()
    pairs: dict[tuple[str, str], PairState] = field(default_factory=dict)
    """Graph: state of each unordered pair (a, b), a before b in display order."""
    random_shd: float = 0.0
    targets: tuple[str, ...] = ()
    """Names of the intervened variables, for the near-tried flag."""
    do: dict[str, float] = field(default_factory=dict)


def random_error_uniform(y_star: float, lo: float, hi: float, scale: float) -> float:
    """r_q = E|U[lo, hi] - y*| / s_Y in closed form (SPEC section 7.3)."""
    w = hi - lo
    if lo <= y_star <= hi:
        return ((y_star - lo) ** 2 + (hi - y_star) ** 2) / (2 * w) / scale
    return abs((lo + hi) / 2 - y_star) / scale


def graph_f1(
    truth: dict[tuple[str, str], PairState], claims: dict[tuple[str, str], str]
) -> tuple[int, int, int, int]:
    """(TP, FP, FN, SHD) for per-pair claims in {"none","forward","backward","both"} (SPEC 7.2)."""
    tp = fp = fn = shd = 0
    for p, t in truth.items():
        s = claims.get(p, "none")
        correct = (
            (t == "none" and s == "none")
            or (t in ("forward", "backward") and s == t)
            or (t == "unoriented" and s != "none")
        )
        if not correct:
            shd += 1
            if s != "none":
                fp += 1
            if t != "none":
                fn += 1
        elif t != "none":
            tp += 1
    return tp, fp, fn, shd


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 1.0


def _random_graph_reference(
    world: World, truth: dict[tuple[str, str], PairState]
) -> tuple[float, float]:
    """(E[F1], E[SHD]) of the random graph policy: per pair none 1/2, each direction 1/4."""
    p_wrong = {"none": 0.5, "forward": 0.75, "backward": 0.75, "unoriented": 0.5}
    shd = float(sum(p_wrong[t] for t in truth.values()))
    rng = stream(world.entropy, Stream.REFERENCE, 1)
    pairs = list(truth)
    draws = rng.choice(4, size=(RANDOM_F1_DRAWS, len(pairs)), p=[0.5, 0.25, 0.25, 0.0])
    labels = np.array(["none", "forward", "backward", "both"])
    f1s = []
    for row in draws:
        claims = {p: str(labels[k]) for p, k in zip(pairs, row, strict=True)}
        tp, fp, fn, _ = graph_f1(truth, claims)
        f1s.append(f1_from_counts(tp, fp, fn))
    return float(np.mean(f1s)), shd


def display_names(world: World) -> list[str]:
    return [world.names[t] for t in world.display_order]


def graph_truth(world: World) -> dict[tuple[str, str], PairState]:
    """Pair states keyed by display-ordered name pairs."""
    topo_states = pair_states(world.d, world.edges(), np.flatnonzero(world.controllable).tolist())
    pos = {t: p for p, t in enumerate(world.display_order)}
    out: dict[tuple[str, str], PairState] = {}
    for (a, b), st in topo_states.items():
        if pos[a] < pos[b]:
            out[(world.names[a], world.names[b])] = st
        else:
            flipped: PairState = {"forward": "backward", "backward": "forward"}.get(st, st)  # type: ignore[assignment]
            out[(world.names[b], world.names[a])] = flipped
    return dict(
        sorted(out.items(), key=lambda kv: (pos[world.index(kv[0][0])], pos[world.index(kv[0][1])]))
    )


def _value_in_range(rng: np.random.Generator, world: World, i: int) -> float:
    return float(round_sig(rng.uniform(world.lo[i], world.hi[i])))


def _named(world: World, do: dict[int, float]) -> dict[str, float]:
    pos = {t: p for p, t in enumerate(world.display_order)}
    return {world.names[i]: v for i, v in sorted(do.items(), key=lambda kv: pos[kv[0]])}


def _pick_target(rng: np.random.Generator, world: World, intervened: set[int]) -> int:
    desc = sorted(world.scm.descendants(intervened) - intervened)
    others = sorted(set(range(world.d)) - intervened - set(desc))
    pool = desc if (desc and (not others or rng.uniform() < DESCENDANT_SHARE)) else others
    return int(rng.choice(pool))


def _predict(rng: np.random.Generator, world: World, qid: str) -> tuple[ExamQuestion, Truth]:
    ctrl = np.flatnonzero(world.controllable)
    for _ in range(MAX_DRAWS):
        k = int(rng.integers(1, min(2, world.d - 1) + 1))
        targets = [int(t) for t in rng.choice(ctrl, size=k, replace=False)]
        do = {t: _value_in_range(rng, world, t) for t in targets}
        y = _pick_target(rng, world, set(targets))
        y_star = float(world.scm.mean(do)[y])
        s = float(world.tau[y])
        r = random_error_uniform(y_star, float(world.lo[y]), float(world.hi[y]), s)
        if r >= GAP_NUMERIC:
            named = _named(world, do)
            q = PredictQuestion(question_id=qid, do=named, target=world.names[y])
            return q, Truth(qid, "predict", s, r, value=y_star, targets=tuple(named), do=named)
    raise RuntimeError("no predict question passes the gap test")


def _counterfactual(
    rng: np.random.Generator, world: World, qid: str, unit_index: int
) -> tuple[ExamQuestion, Truth]:
    ctrl = np.flatnonzero(world.controllable)
    eps = unit_noise(world.entropy, Stream.EXAM_UNITS, [unit_index], world.d)
    record = round_sig(world.scm.sample(eps))[0]
    for _ in range(MAX_DRAWS):
        x = int(rng.choice(ctrl))
        do = {x: _value_in_range(rng, world, x)}
        y = _pick_target(rng, world, {x})
        y_star = float(world.scm.counterfactual(record[None, :], do)[0, y])
        s = float(world.tau[y])
        r = random_error_uniform(y_star, float(world.lo[y]), float(world.hi[y]), s)
        if r >= GAP_NUMERIC:
            unit = UnitRecord(
                unit_id=f"e{unit_index}",
                values={world.names[t]: float(record[t]) for t in world.display_order},
            )
            named = _named(world, do)
            q = CounterfactualQuestion(question_id=qid, unit=unit, do=named, target=world.names[y])
            return q, Truth(
                qid, "counterfactual", s, r, value=y_star, targets=tuple(named), do=named
            )
    raise RuntimeError("no counterfactual question passes the gap test")


def _decide(rng: np.random.Generator, world: World, qid: str) -> tuple[ExamQuestion, Truth]:
    ctrl = np.flatnonzero(world.controllable)
    for _ in range(MAX_DRAWS):
        y = int(rng.integers(world.d))
        levers = [int(t) for t in ctrl if t != y]
        sign = 1.0 if rng.uniform() < 0.5 else -1.0
        options: list[dict[int, float]] = []
        while len(options) < N_DECIDE_OPTIONS:
            k = int(rng.integers(1, min(2, len(levers)) + 1))
            targets = sorted(int(t) for t in rng.choice(levers, size=k, replace=False))
            mids = {t: float(round_sig((world.lo[t] + world.hi[t]) / 2)) for t in targets}
            levels = [(float(world.lo[t]), mids[t], float(world.hi[t])) for t in targets]
            do = {t: lv[int(rng.integers(3))] for t, lv in zip(targets, levels, strict=True)}
            if do not in options:
                options.append(do)
        costs = [float(rng.choice(DECIDE_COSTS)) for _ in options]
        order = sorted(costs)
        if order[N_FEASIBLE - 1] == order[N_FEASIBLE]:
            continue
        limit = order[N_FEASIBLE - 1]
        s = float(world.tau[y])
        util = [sign * float(world.scm.mean(o)[y]) / s for o in options]
        feasible = [k for k, c in enumerate(costs) if c <= limit]
        best_feasible = max(util[k] for k in feasible)
        if max(util[k] for k in range(N_DECIDE_OPTIONS) if k not in feasible) <= best_feasible:
            continue
        r = float(np.mean([best_feasible - util[k] for k in feasible]))
        if r < GAP_DECIDE:
            continue
        ids = [f"o{k + 1}" for k in range(N_DECIDE_OPTIONS)]
        q = DecideQuestion(
            question_id=qid,
            target=world.names[y],
            objective="maximize" if sign > 0 else "minimize",
            options=[
                DecideOption(option_id=i, do=_named(world, o), cost=c)
                for i, o, c in zip(ids, options, costs, strict=True)
            ],
            cost_limit=limit,
        )
        truth = Truth(
            qid,
            "decide",
            s,
            r,
            utilities=dict(zip(ids, util, strict=True)),
            feasible=tuple(ids[k] for k in feasible),
        )
        return q, truth
    raise RuntimeError("no decide question passes the gap test")


def generate_exam(world: World, plan: ExamPlan) -> list[tuple[ExamQuestion, Truth]]:
    """All questions and their truths, in exam order q1, q2, ... (SPEC section 6.2)."""
    rng = stream(world.entropy, Stream.EXAM)
    out: list[tuple[ExamQuestion, Truth]] = []
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"q{counter}"

    for _ in range(plan.graph):
        qid = next_id()
        truth_pairs = graph_truth(world)
        rf1, rshd = _random_graph_reference(world, truth_pairs)
        q = GraphQuestion(question_id=qid, variables=display_names(world), ask_confounded=False)
        out.append((q, Truth(qid, "graph", 1.0, rf1, pairs=truth_pairs, random_shd=rshd)))
    for _ in range(plan.predict):
        out.append(_predict(rng, world, next_id()))
    for k in range(plan.counterfactual):
        out.append(_counterfactual(rng, world, next_id(), k))
    for _ in range(plan.decide):
        out.append(_decide(rng, world, next_id()))
    return out


def all_pairs(names: list[str]) -> list[tuple[str, str]]:
    return list(combinations(names, 2))
