"""Part 9: the feedback module (SPEC section 9).

* Replays reproduce exactly: every replayed unit equals what a fresh environment returns when an
  agent runs that design on those unit ids.
* Replays reveal no hidden structure: the design takes only public arguments, and no hidden
  parameter value appears in any panel.
* The classifier recovers planted mistakes with at least 95% accuracy.
* Arm contents follow the table in SPEC section 9.4, and no message names its arm.
"""

import inspect
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from causalworld.agents.base import Json, run_episode
from causalworld.agents.baselines import CorrelationalAgent, OracleAgent, RandomAgent
from causalworld.bench.fuzz import NUMBER, hidden_numbers
from causalworld.core.world import World
from causalworld.episode.engine import CausalWorldEnv, EpisodeConfig, observation_json
from causalworld.episode.questions import generate_exam
from causalworld.episode.schemas import GraphAnswer, Limits
from causalworld.feedback.arms import PROCEDURE, build_feedback, truncate_note
from causalworld.feedback.claims import (
    DELTA_MIN_SD,
    POWER_TARGET,
    Claim,
    classify,
    controlled_slope,
    power,
    question_claim,
)
from causalworld.feedback.replay import midpoint, replay_for, settling_design
from causalworld.feedback.schemas import NOTE_MAX_WORDS, FeedbackArm, MistakeType

SPEC = Path(__file__).resolve().parents[1] / "docs" / "SPEC.md"


def finished(seed: int, agent: Any = None) -> tuple[CausalWorldEnv, Any]:
    env = CausalWorldEnv()
    card = run_episode(env, agent if agent is not None else RandomAgent(seed), seed).scorecard
    return env, card


# ------------------------------------------------------------------------------- replays


BIG = EpisodeConfig(
    budget=1e9, limits=Limits(max_n=100_000, max_explore_steps=40, max_exam_steps=30)
)
"""A fresh environment that can run any replayed design on units 0..max(ids) in one batch."""


def _fresh_values(seed: int, do: dict[str, float], ids: list[int]) -> dict[str, dict[str, float]]:
    """Run ``do`` in a fresh environment on units 0..max(ids) and return the units asked for."""
    env = CausalWorldEnv(BIG)
    env.reset(seed=seed)
    n = max(ids) + 1
    action: Json = {"type": "experiment", "do": do, "n": n} if do else {"type": "observe", "n": n}
    obs = observation_json(env.step(action))
    assert obs["type"] == "data", obs
    by_id = {u["unit_id"]: u["values"] for u in obs["batch"]["units"]}
    return {f"u{i}": by_id[f"u{i}"] for i in ids}


@pytest.mark.parametrize("arm", [FeedbackArm.REPLAY, FeedbackArm.PLACEBO])
def test_reruns_are_bit_identical_to_the_environment(arm: FeedbackArm) -> None:
    checked = 0
    for seed in range(40):
        env, card = finished(seed)
        fb = build_feedback(arm, env.trajectory(), card, "", env.config.costs)
        panel = fb.message.replay
        if panel is None or panel.kind != "rerun":
            continue
        for b in panel.replay_batches:
            ids = [int(u.unit_id[1:]) for u in b.units]
            fresh = _fresh_values(seed, dict(b.do), ids)
            for u in b.units:
                assert u.values == fresh[u.unit_id]
            checked += 1
    assert checked >= 40  # every replayed batch of every rerun panel, none skipped


def test_rerun_reuses_the_agents_units_at_equal_cost() -> None:
    for seed in range(40):
        env, card = finished(seed)
        fb = build_feedback(FeedbackArm.REPLAY, env.trajectory(), card, "", env.config.costs)
        panel = fb.message.replay
        if panel is None or panel.kind != "rerun" or not fb.replay_cost_matched:
            continue
        own = {u.unit_id for b in panel.agent_batches for u in b.units}
        replayed = [u.unit_id for b in panel.replay_batches for u in b.units]
        assert set(replayed) <= own
        assert len(replayed) == len(set(replayed))
        assert sum(b.cost for b in panel.replay_batches) <= sum(b.cost for b in panel.agent_batches)
        assert len(replayed) >= 4


def test_placebo_matches_replay_format_and_size() -> None:
    for seed in range(40):
        env, card = finished(seed)
        traj = env.trajectory()
        e = build_feedback(FeedbackArm.REPLAY, traj, card, "", env.config.costs).message.replay
        f = build_feedback(FeedbackArm.PLACEBO, traj, card, "", env.config.costs).message.replay
        assert (e is None) == (f is None)
        if e is None or f is None:
            continue
        assert e.kind == f.kind
        assert e.question_id == f.question_id
        assert [b.n for b in e.replay_batches] == [b.n for b in f.replay_batches]
        if e.kind == "rerun":

            def varied(p: Any) -> set[str]:
                b1, b2 = p.replay_batches
                return {k for k in b1.do if b1.do[k] != b2.do.get(k)}

            assert len(varied(e)) == 1
            assert varied(f).isdisjoint(varied(e))  # the placebo varies something else


def test_settling_design_takes_only_public_arguments() -> None:
    params = set(inspect.signature(settling_design).parameters)
    assert params == {"x", "y", "kind", "z", "controllable", "ranges"}
    hi, lo = settling_design(
        "X1",
        "X3",
        "direct",
        {"X2": None},
        ["X1", "X2", "X3"],
        dict.fromkeys(["X1", "X2", "X3"], (0.0, 2.0)),
    )
    assert hi == {"X1": 2.0, "X2": 1.0}
    assert lo == {"X1": 0.0, "X2": 1.0}


def test_feedback_messages_contain_no_hidden_parameters() -> None:
    for seed in range(60):
        env, card = finished(seed)
        hidden, _ = hidden_numbers(env)
        public = set(NUMBER.findall(json.dumps(observation_json(env.reset(seed=seed)))))
        env, card = finished(seed)
        traj = env.trajectory()
        own = set()
        for r in traj.batches:
            own |= set(NUMBER.findall(r.batch.model_dump_json()))
        for arm in FeedbackArm:
            msg = build_feedback(arm, traj, card, "", env.config.costs).message
            text = msg.model_dump_json()
            assert '"arm"' not in text
            leaked = (set(NUMBER.findall(text)) & hidden) - public - own
            if msg.replay is not None:  # replayed data values are data, as in any batch
                for b in msg.replay.replay_batches:
                    leaked -= set(NUMBER.findall(b.model_dump_json()))
            assert not leaked, (seed, arm, leaked)


# ------------------------------------------------------------------------------- arms


def test_arm_contents_follow_the_table() -> None:
    env, card = finished(3)
    traj = env.trajectory()
    for arm in FeedbackArm:
        m = build_feedback(arm, traj, card, "old note", env.config.costs).message
        assert m.note_request.current_note == "old note"
        assert (m.scorecard is not None) == (arm != FeedbackArm.NONE)
        assert (m.diagnosis is not None) == (arm == FeedbackArm.DIAGNOSIS)
        assert (m.procedure is not None) == (arm == FeedbackArm.PROCEDURE)
        if arm not in (FeedbackArm.REPLAY, FeedbackArm.PLACEBO):
            assert m.replay is None
        if m.scorecard is not None:
            assert m.scorecard.questions == []


def test_procedure_text_matches_the_spec() -> None:
    text = SPEC.read_text(encoding="utf-8")
    quoted = re.findall(r"^> (\d\. .*)$", text, re.MULTILINE)
    assert "\n".join(quoted) == PROCEDURE


def test_diagnosis_names_only_the_claims_variables() -> None:
    for seed in range(30):
        env, card = finished(seed)
        m = build_feedback(FeedbackArm.DIAGNOSIS, env.trajectory(), card, "", env.config.costs)
        c = m.classification
        assert m.message.diagnosis is not None
        named = set(re.findall(r"\bX\d+\b", m.message.diagnosis.text))
        if c.claim is not None:
            assert named <= {c.claim.x, c.claim.y}


def test_truncate_note() -> None:
    short = "hold the others fixed"
    assert truncate_note(short) == (short, False)
    long = " ".join(["word"] * (NOTE_MAX_WORDS + 50))
    out, cut = truncate_note(long)
    assert cut
    assert len(out.split()) == NOTE_MAX_WORDS
    out, cut = truncate_note("x" * 3000)
    assert cut
    assert len(out) <= 2400


# ---------------------------------------------------------------------- classifier validation


PLANTS = [
    MistakeType.NEVER_TESTED,
    MistakeType.UNCONTROLLED,
    MistakeType.UNDERPOWERED,
    MistakeType.UNRESOLVED,
    MistakeType.MISREAD,
]
N_PER_ARM = 75  # 2 arms x 75 units x cost 2 = the whole L1 budget


@dataclass(frozen=True)
class Target:
    question_id: str
    claim: Claim
    hold: dict[str, float]
    """The claim's Z, at the question's values (or midpoints when the claim leaves them open)."""


def find_target(env: CausalWorldEnv, kind: str) -> Target | None:
    """The question to plant a mistake on, and the claim a wrong answer to it produces.

    * counterfactual: the first one whose target is a descendant of its intervened variable
      (total kind, Z empty);
    * graph: the graph question answered with an empty graph, so the claim is the first true edge
      in display order (direct kind, Z = every other controllable variable);
    * predict2: the first predict question that sets two variables (total kind, Z non-empty).
    """
    w = env.world
    for idx, (q, truth) in enumerate(generate_exam(w, env.config.exam_plan)):
        wrong: Any
        if kind == "graph" and q.type == "graph":
            wrong = GraphAnswer(edges=[])
        elif kind == "counterfactual" and q.type == "counterfactual":
            (x,) = q.do
            if w.index(q.target) not in w.scm.descendants({w.index(x)}):
                continue
            wrong = _far(w, q.target, truth.value)
        elif kind == "predict2" and q.type == "predict" and len(q.do) == 2:
            wrong = _far(w, q.target, truth.value)
        else:
            continue
        claim = question_claim(w, q, truth, wrong, idx)
        assert claim is not None
        hold = {}
        for z, v in claim.z.items():
            t = w.index(z)
            hold[z] = v if v is not None else midpoint(float(w.lo[t]), float(w.hi[t]))
        return Target(q.question_id, claim, hold)
    return None


def _far(world: World, target: str, value: float | None) -> float:
    t = world.index(target)
    assert value is not None
    return value + 10 * float(world.hi[t] - world.lo[t])


def well_powered_possible(world: World, target: Target) -> bool:
    """Can 75 units per arm reach power 0.8 at delta_min? (Harness side, true variance.)"""
    c = target.claim
    tx, ty = world.index(c.x), world.index(c.y)
    do = {tx: float(world.lo[tx]), **{world.index(k): v for k, v in target.hold.items()}}
    se = (2 * float(world.scm.cov(do)[ty, ty]) / N_PER_ARM) ** 0.5
    return power(DELTA_MIN_SD * float(world.tau[ty]), se) >= POWER_TARGET


class PlantedAgent:
    """Explores so as to commit one mistake type on a chosen question's claim, then answers every
    question exactly except that one. Harness-side: it is given the world and the exam (which
    does not depend on the trajectory)."""

    def __init__(self, world: World, plant: MistakeType, target: Target) -> None:
        self.world, self.plant, self.target = world, plant, target
        self.oracle = OracleAgent(world)
        self.script = self._script()
        self.pending: list[Json] = []

    def _script(self) -> list[Json]:
        w, c, hold = self.world, self.target.claim, self.target.hold
        tx = w.index(c.x)
        lo, hi = float(w.lo[tx]), float(w.hi[tx])
        mid = (lo + hi) / 2

        def exp(v: float, n: int, held: bool = True) -> Json:
            return {"type": "experiment", "do": {c.x: v, **(hold if held else {})}, "n": n}

        if self.plant == MistakeType.NEVER_TESTED:
            return [{"type": "observe", "n": 100}, {"type": "observe", "n": 100}]
        if self.plant == MistakeType.UNCONTROLLED:
            if hold:  # X varied twice but Z never held: not a qualifying contrast (D24)
                return [exp(lo, 50, held=False), exp(hi, 50, held=False)]
            return [exp(hi, 100)]
        if self.plant == MistakeType.UNDERPOWERED:
            return [exp(mid, 2), exp(mid + 1e-3 * (hi - lo), 2)]
        if self.plant == MistakeType.MISREAD:
            return [exp(lo, N_PER_ARM), exp(hi, N_PER_ARM)]
        # UNRESOLVED: well powered by the 0.5 s_Y standard, but the true difference is about
        # 1e-6 of the range effect, so the realised t is decisive with the true sign only by
        # chance (about 0.6%).
        return [exp(lo, N_PER_ARM), exp(lo + 1e-6 * (hi - lo), N_PER_ARM)]

    def act(self, observation: Json) -> Json:
        if observation["type"] == "exam":
            self.pending = list(observation["questions"])
        if observation["status"]["phase"] == "explore":
            return self.script.pop(0) if self.script else {"type": "finish"}
        if not self.pending:
            return {"type": "submit"}
        q = self.pending.pop(0)
        a = self.oracle.answer(q)
        if q["question_id"] == self.target.question_id:
            if q["type"] == "graph":
                a["value"] = {"edges": []}
            else:
                a["value"] = _far(self.world, q["target"], float(a["value"]))
        return a


@pytest.mark.parametrize(
    ("kind", "plant"),
    [(k, p) for k in ("counterfactual", "graph", "predict2") for p in PLANTS],
)
def test_classifier_recovers_planted_mistakes(kind: str, plant: MistakeType) -> None:
    hits = total = skipped = 0
    for seed in range(120 if kind == "counterfactual" else 80):
        env = CausalWorldEnv()
        env.reset(seed=seed)
        target = find_target(env, kind)
        if target is None:
            continue
        needs_power = plant in (MistakeType.UNRESOLVED, MistakeType.MISREAD)
        if needs_power and not well_powered_possible(env.world, target):
            skipped += 1  # the plant cannot be made in this world at the L1 budget
            continue
        c0 = target.claim
        if plant == MistakeType.UNRESOLVED and not controlled_slope(
            env.world, c0.x, c0.y, target.hold
        ):
            skipped += 1  # a true null read as null is a misread by definition, not unresolved
            continue
        run_episode(env, PlantedAgent(env.world, plant, target), seed)
        c = classify(env.trajectory())
        assert c.claim is not None
        assert (c.claim.question_id, c.claim.x, c.claim.y) == (
            target.question_id,
            target.claim.x,
            target.claim.y,
        )
        total += 1
        hits += c.mistake == plant
    assert total >= 40, (total, skipped)
    assert hits / total >= 0.95, (kind, plant, hits, total, skipped)


def test_correlational_agent_is_never_tested_or_fine() -> None:
    for seed in range(20):
        env, _ = finished(seed, CorrelationalAgent())
        assert classify(env.trajectory()).mistake in (
            MistakeType.NEVER_TESTED,
            MistakeType.NO_IMPORTANT_MISTAKE,
        )


def test_misread_placebo_matches_the_real_reanalysis_format_when_possible() -> None:
    matched = 0
    for seed in range(60):
        env = CausalWorldEnv()
        env.reset(seed=seed)
        target = find_target(env, "counterfactual")
        if target is None or not well_powered_possible(env.world, target):
            continue
        run_episode(env, PlantedAgent(env.world, MistakeType.MISREAD, target), seed)
        traj = env.trajectory()
        c = classify(traj)
        if c.mistake != MistakeType.MISREAD:
            continue
        real = replay_for(env.world, c, traj.batches, env.config.costs, placebo=False)
        fake = replay_for(env.world, c, traj.batches, env.config.costs, placebo=True)
        assert real is not None
        assert fake is not None
        if fake.variable == "":
            continue  # documented fallback (docs/STATUS.md, known limitations)
        e, f = real.panel, fake.panel
        assert [b.batch_id for b in e.agent_batches] == [b.batch_id for b in f.agent_batches]
        assert e.comparison is not None
        assert f.comparison is not None
        assert [g.label for g in e.comparison.groups] == [g.label for g in f.comparison.groups]
        assert f.comparison.target != e.comparison.target
        matched += 1
    assert matched >= 20

def test_feedback_message_roundtrips_json() -> None:
    from causalworld.feedback.schemas import Feedback, FeedbackArm
    fb = Feedback(arm=FeedbackArm.A, message={"type": "feedback", "arm": "A"})
    j = fb.model_dump_json()
    fb2 = Feedback.model_validate_json(j)
    assert fb2.arm == FeedbackArm.A

def test_arm_A_produces_no_mistake_classification() -> None:
    from causalworld.feedback.arms import build_feedback
    from causalworld.feedback.schemas import FeedbackArm
    from causalworld.agents.base import run_episode
    from causalworld.agents.baselines import RandomAgent
    from causalworld.episode.engine import CausalWorldEnv
    env = CausalWorldEnv()
    card = run_episode(env, RandomAgent(0), 0).scorecard
    fb = build_feedback(FeedbackArm.A, env.trajectory(), card, "", env.config.costs)
    assert fb.arm == FeedbackArm.A
    assert fb.mistake is None

def test_arm_F_message_does_not_contain_scm_parameters() -> None:
    import json
    from causalworld.feedback.arms import build_feedback
    from causalworld.feedback.schemas import FeedbackArm
    from causalworld.agents.base import run_episode
    from causalworld.agents.baselines import ExperimentalAgent
    from causalworld.episode.engine import CausalWorldEnv
    env = CausalWorldEnv()
    card = run_episode(env, ExperimentalAgent(seed=7), 7).scorecard
    fb = build_feedback(FeedbackArm.F, env.trajectory(), card, "", env.config.costs)
    msg_text = json.dumps(fb.message.model_dump(mode="json"))
    assert "weights" not in msg_text
    assert "noise_std" not in msg_text
