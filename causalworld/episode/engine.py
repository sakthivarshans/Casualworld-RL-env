"""Episode engine (docs/SPEC.md section 5).

One engine, many adapters: ``CausalWorldEnv`` takes actions as JSON text, dicts or schema models,
and returns schema models. ``step`` never raises for anything an agent can send.

Harness-only accessors (``scorecard``, ``truth_record``, ``trajectory``) refuse to run before
the episode is DONE, so ground truth cannot leak mid-episode through them (brief section 9).
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from causalworld.core.seeding import DEV_SALT, Stream, unit_noise
from causalworld.core.world import World, generate_world, round_sig
from causalworld.episode.questions import ExamQuestion, Truth, display_names, generate_exam
from causalworld.episode.schemas import (
    ACTION_ADAPTER,
    SCHEMA_VERSION,
    Action,
    AnswerAckObservation,
    AnswerAction,
    Batch,
    BudgetUse,
    CostSpec,
    CounterfactualQuestion,
    DataObservation,
    DecideAnswer,
    DecideQuestion,
    EndObservation,
    ErrorCode,
    ErrorInfo,
    ErrorObservation,
    ExamObservation,
    ExamPlan,
    ExperimentAction,
    FinishAction,
    GraphAnswer,
    GraphQuestion,
    Limits,
    ObserveAction,
    Phase,
    PredictQuestion,
    ResetObservation,
    Scorecard,
    Skin,
    Status,
    SubmitAction,
    UnitRecord,
    VariableSpec,
)
from causalworld.episode.scoring import AnswerValue, build_scorecard

Observation = (
    ResetObservation
    | DataObservation
    | ErrorObservation
    | ExamObservation
    | AnswerAckObservation
    | EndObservation
)

GOAL_TEXT = (
    "Find out how these variables cause each other by observing and experimenting. After you "
    "finish you will be asked: the direct causal edges, the mean of a variable under new "
    "interventions, what a given unit's value would have been under an intervention, and which "
    "intervention is best within a cost limit."
)


@dataclass(frozen=True)
class EpisodeConfig:
    """L1 defaults (SPEC section 5.2)."""

    budget: float = 300.0
    costs: CostSpec = field(
        default_factory=lambda: CostSpec(
            observe_per_unit=1.0, experiment_per_unit=2.0, invalid_action=1.0
        )
    )
    limits: Limits = field(
        default_factory=lambda: Limits(max_n=100, max_explore_steps=40, max_exam_steps=30)
    )
    exam_plan: ExamPlan = field(
        default_factory=lambda: ExamPlan(graph=1, predict=4, counterfactual=3, decide=2)
    )


L1_CONFIG = EpisodeConfig()


@dataclass
class BatchRecord:
    """Engine-side record of a batch: the public batch plus the unit indices behind it."""

    batch: Batch
    unit_indices: tuple[int, ...]
    step: int


class EpisodeNotDoneError(RuntimeError):
    pass


# Not thread-safe: create one env per thread/process
class CausalWorldEnv:
    def __init__(self, config: EpisodeConfig = L1_CONFIG) -> None:
        self.config = config
        self._world: World | None = None

    # ----------------------------------------------------------------- lifecycle

    def reset(
        self,
        seed: int,
        level: int = 1,
        skin: Skin = "anonymous",
        *,
        salt: str = DEV_SALT,
        family: str | None = None,
        episode_id: str | None = None,
    ) -> ResetObservation:
        if skin != "anonymous":
            raise NotImplementedError("themed and misleading skins are provisional (Part 12)")
        world = generate_world(seed, level, salt=salt, family=family)  # type: ignore[arg-type]
        return self.reset_world(world, skin=skin, episode_id=episode_id)

    def reset_world(
        self, world: World, *, skin: Skin = "anonymous", episode_id: str | None = None
    ) -> ResetObservation:
        """Start an episode on a given world (harness use, e.g. replaying a stored world)."""
        self._world = world
        self._skin = skin
        digest = hashlib.sha256(f"{world.entropy}|{skin}".encode()).hexdigest()[:12]
        self.episode_id = episode_id or f"ep-{digest}"
        self._phase = Phase.EXPLORE
        self._step = 0
        self._phase_steps = 0
        self._spent = 0.0
        self._next_unit = 0
        self._batches: list[BatchRecord] = []
        self._invalid = 0
        self._observe_units = 0
        self._experiment_units = 0
        self._questions: list[ExamQuestion] = []
        self._truths: list[Truth] = []
        self._answers: dict[str, AnswerValue] = {}
        self._events: list[dict[str, Any]] = []
        self._end_reason: str | None = None
        return ResetObservation(
            schema_version=SCHEMA_VERSION,
            episode_id=self.episode_id,
            level=world.level,
            skin=skin,
            variables=[
                VariableSpec(
                    name=world.names[t],
                    label=world.names[t],
                    range=(float(world.lo[t]), float(world.hi[t])),
                    controllable=bool(world.controllable[t]),
                    intervention_cost=float(world.intervention_cost[t]),
                )
                for t in world.display_order
            ],
            costs=self.config.costs,
            limits=self.config.limits,
            exam_plan=self.config.exam_plan,
            goal=GOAL_TEXT,
            status=self._status(),
        )

    @property
    def world(self) -> World:
        if self._world is None:
            raise RuntimeError("call reset() first")
        return self._world

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def done(self) -> bool:
        return self._world is not None and self._phase is Phase.DONE

    # ------------------------------------------------------------------- status

    @property
    def remaining(self) -> float:
        return max(0.0, self.config.budget - self._spent)

    def _status(self) -> Status:
        lim = self.config.limits
        cap = {
            Phase.EXPLORE: lim.max_explore_steps,
            Phase.EXAM: lim.max_exam_steps,
            Phase.DONE: 0,
        }[self._phase]
        return Status(
            phase=self._phase,
            step=self._step,
            steps_remaining=max(0, cap - self._phase_steps),
            budget_total=self.config.budget,
            budget_remaining=round(self.remaining, 9),
        )

    def state(self) -> dict[str, Any]:
        """Public state: status, the agent's own batches, and the exam once it exists."""
        return {
            "episode_id": self.episode_id,
            "status": self._status().model_dump(mode="json"),
            "batches": [r.batch.model_dump(mode="json") for r in self._batches],
            "questions": [q.model_dump(mode="json") for q in self._questions],
            "answered": sorted(self._answers),
        }

    # --------------------------------------------------------------------- step

    def step(self, action: str | Mapping[str, Any] | BaseModel) -> Observation:
        """Apply one agent action. Never raises for agent input (SPEC section 5)."""
        world = self.world
        if self._phase is Phase.DONE:
            return self._error(
                ErrorCode.WRONG_PHASE,
                "The episode is over; no further actions are accepted.",
                charge=False,
            )
        lim = self.config.limits
        cap = lim.max_explore_steps if self._phase is Phase.EXPLORE else lim.max_exam_steps
        if self._phase_steps >= cap:
            self._step += 1
            if self._phase is Phase.EXPLORE:
                return self._start_exam("step_limit")
            return self._end("step_limit")
        self._step += 1
        self._phase_steps += 1
        parsed = self._parse(action)
        if isinstance(parsed, ErrorObservation):
            return parsed
        if self._phase is Phase.EXPLORE:
            if isinstance(parsed, ObserveAction):
                return self._observe(world, parsed)
            if isinstance(parsed, ExperimentAction):
                return self._experiment(world, parsed)
            if isinstance(parsed, FinishAction):
                return self._start_exam("finished")
            return self._error(
                ErrorCode.WRONG_PHASE,
                f"'{parsed.type}' is only allowed during the exam; "
                "explore with observe, experiment or finish.",
            )
        if isinstance(parsed, AnswerAction):
            return self._answer(parsed)
        if isinstance(parsed, SubmitAction):
            return self._end("submitted")
        return self._error(
            ErrorCode.WRONG_PHASE,
            f"'{parsed.type}' is only allowed while exploring; answer questions or submit.",
        )

    def _parse(self, action: str | Mapping[str, Any] | BaseModel) -> Action | ErrorObservation:
        try:
            if isinstance(action, str | bytes):
                return ACTION_ADAPTER.validate_json(action)
            if isinstance(action, BaseModel):
                return ACTION_ADAPTER.validate_python(action.model_dump())
            return ACTION_ADAPTER.validate_python(action)
        except ValidationError as exc:
            # Up to three problems: a union field (an answer value) fails once per accepted
            # form, and only showing the first form's error ("valid number") misleads.
            parts = []
            for err in exc.errors(include_url=False, include_input=False)[:3]:
                loc = ".".join(str(p) for p in err.get("loc", ())) or "action"
                parts.append(f"{loc}: {err.get('msg', 'invalid')}")
            msg = (
                f"Could not read the action ({'; '.join(parts)}). "
                "Expected a JSON object with a valid 'type'."
            )
            return self._error(ErrorCode.MALFORMED, msg)
        except Exception:
            return self._error(
                ErrorCode.MALFORMED,
                "Could not read the action. Expected a JSON object with a valid 'type'.",
            )

    # ----------------------------------------------------------------- explore

    def _check_n(self, n: int) -> ErrorObservation | None:
        if not 1 <= n <= self.config.limits.max_n:
            return self._error(
                ErrorCode.BAD_N,
                f"n = {n} is not allowed; use 1 <= n <= {self.config.limits.max_n}.",
            )
        return None

    def _charge(self, cost: float) -> ErrorObservation | None:
        if cost > self.remaining + 1e-9:
            return self._error(
                ErrorCode.OVER_BUDGET,
                f"This action costs {cost:g} but only {self.remaining:g} of the budget remains.",
            )
        self._spent += cost
        return None

    def _new_batch(
        self, world: World, kind: str, do_named: dict[str, float], n: int, cost: float
    ) -> DataObservation:
        idx = tuple(range(self._next_unit, self._next_unit + n))
        self._next_unit += n
        do_topo = {world.index(k): v for k, v in do_named.items()}
        values = self.evaluate_units(world, idx, do_topo)
        order = list(world.display_order)
        units = [
            UnitRecord(
                unit_id=f"u{u}",
                values={world.names[t]: float(row[t]) for t in order},
            )
            for u, row in zip(idx, values, strict=True)
        ]
        ordered_do = {
            world.names[t]: do_named[world.names[t]] for t in order if world.names[t] in do_named
        }
        batch = Batch(
            batch_id=f"b{len(self._batches) + 1}",
            kind=kind,
            do=ordered_do,
            n=n,
            cost=cost,
            units=units,
        )
        self._batches.append(BatchRecord(batch=batch, unit_indices=idx, step=self._step))
        self._events.append({"step": self._step, "kind": kind, "batch_id": batch.batch_id})
        return DataObservation(status=self._status(), batch=batch)

    @staticmethod
    def evaluate_units(
        world: World, unit_indices: tuple[int, ...], do_topo: Mapping[int, float]
    ) -> np.ndarray:
        """Values of the given units under a hard intervention, as reported (6 s.f.).

        Unit noise depends only on the unit index (SPEC section 3.4), so this is also how
        feedback replays rerun a unit under another design.
        """
        eps = unit_noise(world.entropy, Stream.UNITS, unit_indices, world.d)
        values = round_sig(world.scm.sample(eps, do_topo))
        for t, v in do_topo.items():
            values[:, t] = v  # report exactly the value the agent set
        return values

    def _observe(self, world: World, a: ObserveAction) -> Observation:
        if (err := self._check_n(a.n)) is not None:
            return err
        cost = a.n * self.config.costs.observe_per_unit
        if (err := self._charge(cost)) is not None:
            return err
        self._observe_units += a.n
        return self._new_batch(world, "observe", {}, a.n, cost)

    def _experiment(self, world: World, a: ExperimentAction) -> Observation:
        for name in a.do:
            if name not in world.names:
                return self._error(
                    ErrorCode.UNKNOWN_VARIABLE,
                    f"Unknown variable '{name}'. Variables are: {', '.join(display_names(world))}.",
                )
        for name in a.do:
            if not world.controllable[world.index(name)]:
                return self._error(
                    ErrorCode.NOT_CONTROLLABLE, f"'{name}' cannot be set in an experiment."
                )
        for name, v in a.do.items():
            t = world.index(name)
            lo, hi = float(world.lo[t]), float(world.hi[t])
            if not lo <= v <= hi:
                return self._error(
                    ErrorCode.OUT_OF_RANGE,
                    f"{name} = {v:g} is outside its allowed range [{lo:g}, {hi:g}].",
                )
        if (err := self._check_n(a.n)) is not None:
            return err
        per_unit = self.config.costs.experiment_per_unit + sum(
            float(world.intervention_cost[world.index(k)]) for k in a.do
        )
        cost = a.n * per_unit
        if (err := self._charge(cost)) is not None:
            return err
        self._experiment_units += a.n
        return self._new_batch(world, "experiment", dict(a.do), a.n, cost)

    # -------------------------------------------------------------------- exam

    def _start_exam(self, reason: str) -> ExamObservation:
        self._phase = Phase.EXAM
        self._phase_steps = 0
        exam = generate_exam(self.world, self.config.exam_plan)
        self._questions = [q for q, _ in exam]
        self._truths = [t for _, t in exam]
        self._events.append({"step": self._step, "kind": "exam", "reason": reason})
        return ExamObservation(status=self._status(), reason=reason, questions=self._questions)

    def _answer(self, a: AnswerAction) -> Observation:
        q = next((q for q in self._questions if q.question_id == a.question_id), None)
        if q is None:
            return self._error(
                ErrorCode.UNKNOWN_QUESTION, f"There is no question '{a.question_id}'."
            )
        if a.question_id in self._answers:
            return self._error(
                ErrorCode.ALREADY_ANSWERED,
                f"Question '{a.question_id}' has already been answered; answers are final.",
            )
        value = a.value
        if isinstance(q, GraphQuestion):
            if not isinstance(value, GraphAnswer):
                return self._error(
                    ErrorCode.WRONG_ANSWER_TYPE,
                    f"Question '{q.question_id}' needs a graph: "
                    '{"edges": [[cause, effect], ...]}.',
                )
            names = set(q.variables)
            for pair in [*value.edges, *value.confounded]:
                for name in pair:
                    if name not in names:
                        return self._error(
                            ErrorCode.UNKNOWN_VARIABLE,
                            f"Unknown variable '{name}' in the graph answer.",
                        )
                if pair[0] == pair[1]:
                    return self._error(
                        ErrorCode.MALFORMED, f"Self-loop {pair[0]} -> {pair[1]} is not allowed."
                    )
        elif isinstance(q, PredictQuestion | CounterfactualQuestion):
            if not isinstance(value, float | int):
                return self._error(
                    ErrorCode.WRONG_ANSWER_TYPE, f"Question '{q.question_id}' needs a number."
                )
            value = float(value)
        elif isinstance(q, DecideQuestion):
            if not isinstance(value, DecideAnswer):
                return self._error(
                    ErrorCode.WRONG_ANSWER_TYPE,
                    f'Question \'{q.question_id}\' needs an option: {{"option_id": "o1"}}.',
                )
            if value.option_id not in {o.option_id for o in q.options}:
                return self._error(
                    ErrorCode.INVALID_OPTION,
                    f"Question '{q.question_id}' has no option '{value.option_id}'.",
                )
        self._answers[a.question_id] = value
        self._events.append({"step": self._step, "kind": "answer", "question_id": a.question_id})
        unanswered = [q.question_id for q in self._questions if q.question_id not in self._answers]
        if not unanswered:
            return self._end("all_answered")
        return AnswerAckObservation(
            status=self._status(), question_id=a.question_id, unanswered=unanswered
        )

    def _end(self, reason: str) -> EndObservation:
        self._phase = Phase.DONE
        self._end_reason = reason
        unanswered = [q.question_id for q in self._questions if q.question_id not in self._answers]
        self._events.append({"step": self._step, "kind": "end", "reason": reason})
        return EndObservation(status=self._status(), reason=reason, unanswered=unanswered)

    def _error(self, code: ErrorCode, message: str, *, charge: bool = True) -> ErrorObservation:
        cost = min(self.config.costs.invalid_action, self.remaining) if charge else 0.0
        self._spent += cost
        if charge:
            self._invalid += 1
        self._events.append({"step": self._step, "kind": "error", "code": code.value})
        return ErrorObservation(
            status=self._status(),
            error=ErrorInfo(code=code, message=message, cost_charged=cost),
        )

    # ---------------------------------------------------------- harness only

    def _require_done(self) -> None:
        if not self.done:
            raise EpisodeNotDoneError(
                "ground truth and scores are only available after the episode ends"
            )

    def budget_use(self) -> BudgetUse:
        total = self.config.budget
        return BudgetUse(
            spent=round(self._spent, 9),
            total=total,
            fraction=min(1.0, self._spent / total) if total else 0.0,
            observe_units=self._observe_units,
            experiment_units=self._experiment_units,
            invalid_actions=self._invalid,
        )

    def scorecard(self) -> Scorecard:
        self._require_done()
        return build_scorecard(self.episode_id, self._truths, self._answers, self.budget_use())

    def trajectory(self) -> "Trajectory":
        self._require_done()
        return Trajectory(
            episode_id=self.episode_id,
            world=self.world,
            batches=list(self._batches),
            questions=list(self._questions),
            truths=list(self._truths),
            answers=dict(self._answers),
            events=list(self._events),
        )

    def truth_record(self) -> dict[str, Any]:
        """Harness-only ground truth, written after DONE (SPEC section 10, rule 5)."""
        self._require_done()
        w = self.world
        return {
            "episode_id": self.episode_id,
            "world": {
                "version": w.version,
                "seed": w.seed,
                "level": w.level,
                "family": w.family,
                "names": list(w.names),
                "edges": w.named_edges(),
                "A": w.scm.A.tolist(),
                "c": w.scm.c.tolist(),
                "sigma": w.scm.sigma.tolist(),
            },
            "questions": [
                {
                    "question_id": t.question_id,
                    "type": t.question_type,
                    "value": t.value,
                    "scale": t.scale,
                    "random_reference": t.random_reference,
                    "utilities": t.utilities,
                    "feasible": list(t.feasible),
                    "pairs": {f"{a}|{b}": s for (a, b), s in t.pairs.items()},
                    "near_tried": near_tried(t, self._batches, w),
                }
                for t in self._truths
            ],
            "end_reason": self._end_reason,
        }


@dataclass
class Trajectory:
    """Everything the feedback module needs, available only after DONE."""

    episode_id: str
    world: World
    batches: list[BatchRecord]
    questions: list[ExamQuestion]
    truths: list[Truth]
    answers: dict[str, AnswerValue]
    events: list[dict[str, Any]]


def near_tried(truth: Truth, batches: list[BatchRecord], world: World) -> bool:
    """SPEC section 6.1: same target set and every value within 0.1 s of the question's."""
    if truth.question_type != "predict":
        return False
    for rec in batches:
        do = rec.batch.do
        if set(do) == set(truth.do) and all(
            abs(do[k] - v) <= 0.1 * float(world.tau[world.index(k)]) for k, v in truth.do.items()
        ):
            return True
    return False


def observation_json(obs: BaseModel) -> dict[str, Any]:
    """The plain-JSON form adapters hand to agents."""
    out: dict[str, Any] = json.loads(obs.model_dump_json())
    return out
