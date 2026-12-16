"""Claim classification: find the first important mistake in a trajectory (SPEC §9)."""
"""Claims, qualifying contrasts and mistake classification (SPEC sections 9.1 and 9.2).

Everything here runs on the harness side after the episode (``Trajectory``), so it may use the
true model. Nothing computed here is shown to the agent except through ``arms.py``, which shows
only the mistake type, the claim's variable names, and data the agent could have produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from causalworld.core.world import World
from causalworld.episode.engine import BatchRecord, Trajectory
from causalworld.episode.questions import ExamQuestion, Truth
from causalworld.episode.schemas import (
    CounterfactualQuestion,
    DecideAnswer,
    DecideQuestion,
    GraphAnswer,
    PredictQuestion,
)
from causalworld.episode.scoring import graph_claims, points, score_question
from causalworld.feedback.schemas import MistakeType

LOSS_THRESHOLD  # claim qualifies when loss >= this value (fraction of max skill gap) = 0.25
"""A question yields a claim when points < 0.75, i.e. loss = 1 - points > 0.25."""
POWER_TARGET = 0.8
DELTA_MIN_SD = 0.5
"""SPEC D22: at 0.15 s_Y and the L1 budget (at most about 75 units per arm) power is about 0.18,
so a true null could never count as well tested; at 0.5 s_Y it is about 0.86 when Var(Y | do)
is close to s_Y^2 (higher when the intervention removes variance)."""
T_READ = 2.5
Z_975 = 1.959963984540054

Kind = Literal["direct", "total"]


@dataclass(frozen=True)
class Claim:
    question_id: str
    question_index: int
    loss: float
    x: str
    y: str
    kind: Kind
    z: dict[str, float | None]
    """Variables to hold fixed (any common value qualifies, SPEC 9.2). The value is the
    question's own value (predict), used by the settling design, or None (the design then uses
    the midpoint)."""


@dataclass(frozen=True)
class Contrast:
    a: BatchRecord
    b: BatchRecord
    power: float
    true_delta: float
    estimate: float
    standard_error: float
    """Estimate and SE of mean_a(Y) - mean_b(Y) from the agent's own data."""


@dataclass(frozen=True)
class Classification:
    mistake: MistakeType
    claim: Claim | None
    contrasts: tuple[Contrast, ...] = ()
    pooled_t: float | None = None


# ------------------------------------------------------------------------------------- claims


def _graph_claim(world: World, truth: Truth, answer: object, idx: int, loss: float) -> Claim | None:
    claimed = graph_claims(answer, truth) if isinstance(answer, GraphAnswer) else {}
    ctrl = [world.names[t] for t in world.display_order if world.controllable[t]]
    for (a, b), state in truth.pairs.items():
        got = claimed.get((a, b), "none")
        wrong = got in ("none", "both") if state == "unoriented" else got != state
        if not wrong:
            continue
        if state == "backward" or (state == "none" and got == "backward"):
            x, y = b, a
        else:
            x, y = a, b
        z: dict[str, float | None] = {v: None for v in ctrl if v not in (x, y)}
        return Claim(truth.question_id, idx, loss, x, y, "direct", z)
    return None


def controlled_slope(world: World, x: str, y: str, z: dict[str, float]) -> float:
    """d E[Y | do(X = x, Z = z)] / dx: the effect of X on Y with Z held at the given values."""
    tx, ty = world.index(x), world.index(y)
    base = {world.index(k): v for k, v in z.items()}
    m0 = world.scm.mean({**base, tx: 0.0})[ty]
    m1 = world.scm.mean({**base, tx: 1.0})[ty]
    return float(m1 - m0)


def _utility(world: World, q: DecideQuestion, do: dict[str, float]) -> float:
    sign = 1.0 if q.objective == "maximize" else -1.0
    t = world.index(q.target)
    return sign * float(world.scm.mean({world.index(k): v for k, v in do.items()})[t])


def _decide_variable(world: World, q: DecideQuestion, truth: Truth, answer: object) -> str:
    best_id = max(truth.feasible, key=lambda k: truth.utilities[k])
    options = {o.option_id: dict(o.do) for o in q.options}
    best = options[best_id]
    chosen = options.get(answer.option_id, {}) if isinstance(answer, DecideAnswer) else {}

    def contribution(do: dict[str, float], v: str) -> float:
        if v not in do:
            return 0.0
        rest = {k: val for k, val in do.items() if k != v}
        return _utility(world, q, do) - (_utility(world, q, rest) if rest else 0.0)

    names = [n for n in (world.names[t] for t in world.display_order) if n in best or n in chosen]
    return max(names, key=lambda v: abs(contribution(best, v) - contribution(chosen, v)))


def question_claim(
    world: World, q: ExamQuestion, truth: Truth, answer: object, idx: int
) -> Claim | None:
    """The claim of one question if it was scored and lost more than 0.25 points (SPEC 9.1)."""
    scored = score_question(truth, answer)  # type: ignore[arg-type]
    if not scored.result.scored or scored.result.skill is None:
        return None
    loss = 1.0 - points(scored.result.skill)
    if loss <= LOSS_THRESHOLD:
        return None
    if isinstance(q, PredictQuestion):
        s = dict(q.do)
        y = q.target

        def strength(v: str) -> float:
            zv = {k: val for k, val in s.items() if k != v}
            t = world.index(v)
            span = float(world.hi[t] - world.lo[t])
            return abs(controlled_slope(world, v, y, zv)) * span

        x = max(s, key=strength)  # ties keep the question's order
        z: dict[str, float | None] = {k: v for k, v in s.items() if k != x}
        return Claim(truth.question_id, idx, loss, x, y, "total", z)
    if isinstance(q, CounterfactualQuestion):
        (x,) = q.do
        return Claim(truth.question_id, idx, loss, x, q.target, "total", {})
    if isinstance(q, DecideQuestion):
        x = _decide_variable(world, q, truth, answer)
        return Claim(truth.question_id, idx, loss, x, q.target, "total", {})
    return _graph_claim(world, truth, answer, idx, loss)


def important_claim(traj: Trajectory) -> Claim | None:
    """The claim with the largest loss; ties go to the earlier question (SPEC 9.1)."""
    best: Claim | None = None
    for idx, (q, truth) in enumerate(zip(traj.questions, traj.truths, strict=True)):
        c = question_claim(traj.world, q, truth, traj.answers.get(truth.question_id), idx)
        if c is not None and (best is None or c.loss > best.loss):
            best = c
    return best


# ---------------------------------------------------------------------------- classification


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def power(delta: float, se: float) -> float:
    if se <= 0:
        return 1.0 if delta != 0 else 0.0
    r = abs(delta) / se
    return _norm_cdf(r - Z_975) + _norm_cdf(-r - Z_975)


def _column(world: World, rec: BatchRecord, name: str) -> np.ndarray:
    return np.array([u.values[name] for u in rec.batch.units], dtype=float)


def qualifies(claim: Claim, a: BatchRecord, b: BatchRecord) -> bool:
    """SPEC 9.2 with D24: X set to different values; Y not set; both batches set the same
    variables, all at equal values except X; and every z in Z is among them."""
    da, db = a.batch.do, b.batch.do
    if claim.x not in da or claim.x not in db or da[claim.x] == db[claim.x]:
        return False
    if claim.y in da or claim.y in db:
        return False  # Y itself was set: the contrast says nothing about Y
    if set(da) != set(db) or any(da[k] != db[k] for k in da if k != claim.x):
        return False
    return all(z in da for z in claim.z)


def qualifying_contrasts(world: World, claim: Claim, batches: list[BatchRecord]) -> list[Contrast]:
    ty = world.index(claim.y)
    s_y = float(world.tau[ty])
    out = []
    for i, a in enumerate(batches):
        for b in batches[i + 1 :]:
            if not qualifies(claim, a, b):
                continue
            do_a = {world.index(k): v for k, v in a.batch.do.items()}
            do_b = {world.index(k): v for k, v in b.batch.do.items()}
            delta = float(world.scm.mean(do_a)[ty] - world.scm.mean(do_b)[ty])
            v_a = float(world.scm.cov(do_a)[ty, ty])
            v_b = float(world.scm.cov(do_b)[ty, ty])
            se_true = math.sqrt(v_a / a.batch.n + v_b / b.batch.n)
            pw = power(max(abs(delta), DELTA_MIN_SD * s_y), se_true)
            ya, yb = _column(world, a, claim.y), _column(world, b, claim.y)
            va = float(ya.var(ddof=1)) if len(ya) > 1 else v_a
            vb = float(yb.var(ddof=1)) if len(yb) > 1 else v_b
            est = float(ya.mean() - yb.mean())
            se = math.sqrt(va / len(ya) + vb / len(yb))
            out.append(Contrast(a, b, pw, delta, est, se))
    return out


def _pooled_slope_t(claim: Claim, contrasts: list[Contrast]) -> float:
    """Inverse-variance pooled t of the per-unit-X slope over the contrasts."""
    num = den = 0.0
    for c in contrasts:
        dx = c.a.batch.do[claim.x] - c.b.batch.do[claim.x]
        slope, se = c.estimate / dx, c.standard_error / abs(dx)
        if se <= 0:
            return math.copysign(math.inf, slope) if slope else 0.0
        w = 1.0 / se**2
        num += w * slope
        den += w
    return (num / den) * math.sqrt(den)


def true_slope(world: World, claim: Claim, contrast: Contrast) -> float:
    """The true effect the contrast estimates, per unit of X (Z held as in the contrast)."""
    z = {k: contrast.a.batch.do[k] for k in claim.z}
    if claim.kind == "direct":
        z = {k: v for k, v in contrast.a.batch.do.items() if k not in (claim.x, claim.y)}
    return controlled_slope(world, claim.x, claim.y, z)


def classify_claim(world: World, claim: Claim, batches: list[BatchRecord]) -> Classification:
    if not any(claim.x in r.batch.do for r in batches):
        return Classification(MistakeType.NEVER_TESTED, claim)
    contrasts = qualifying_contrasts(world, claim, batches)
    if not contrasts:
        return Classification(MistakeType.UNCONTROLLED, claim)
    strong = [c for c in contrasts if c.power >= POWER_TARGET]
    if not strong:
        return Classification(MistakeType.UNDERPOWERED, claim, tuple(contrasts))
    t = _pooled_slope_t(claim, strong)
    truth = true_slope(world, claim, max(strong, key=lambda c: c.power))
    if abs(truth) > 1e-9:
        right = abs(t) >= T_READ and math.copysign(1.0, t) == math.copysign(1.0, truth)
    else:
        right = abs(t) < T_READ
    mistake = MistakeType.MISREAD if right else MistakeType.UNRESOLVED
    return Classification(mistake, claim, tuple(strong), t)


def classify(traj: Trajectory) -> Classification:
    """The first important mistake of an episode (SPEC 9.2), or ``none``."""
    claim = important_claim(traj)
    if claim is None:
        return Classification(MistakeType.NO_IMPORTANT_MISTAKE, None)
    return classify_claim(traj.world, claim, traj.batches)
