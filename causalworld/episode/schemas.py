"""Wire schemas for the episode protocol (docs/SPEC.md sections 5, 6 and 7).

Data definitions only: no behaviour. Every message is a JSON object with a ``type`` field.
Structural problems (wrong type, unknown field, NaN, ...) are rejected here and reported by
the engine as ``ErrorCode.MALFORMED``; semantic problems (unknown variable, out of range,
over budget, ...) are checked by the engine against the episode and reported with their own
codes. Neither ever raises out of ``env.step``.
"""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, Strict, TypeAdapter

SCHEMA_VERSION = "0.2.0"

# Numbers are strict: JSON true or "4.7" is malformed, not silently coerced. Integers are
# accepted where a float is expected.
FiniteFloat = Annotated[float, Strict(), Field(allow_inf_nan=False)]
NonNegFloat = Annotated[float, Strict(), Field(ge=0, allow_inf_nan=False)]
UnitInterval = Annotated[float, Strict(), Field(ge=0, le=1, allow_inf_nan=False)]
PosInt = Annotated[int, Strict(), Field(ge=1)]
Count = Annotated[int, Strict(), Field(ge=0)]
VarName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]
Identifier = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")]
Assignment = dict[VarName, FiniteFloat]
"""A hard intervention: variable name -> value it is set to."""

Level = Literal[1, 2, 3]
Skin = Literal["anonymous", "themed", "misleading"]
QuestionType = Literal["graph", "predict", "counterfactual", "decide"]


class Message(BaseModel):
    """Base for all wire messages: unknown fields are rejected, instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Phase(StrEnum):
    EXPLORE = "explore"
    EXAM = "exam"
    DONE = "done"


# --------------------------------------------------------------------------- actions


class ObserveAction(Message):
    type: Literal["observe"] = "observe"
    n: PosInt


class ExperimentAction(Message):
    type: Literal["experiment"] = "experiment"
    do: Annotated[Assignment, Field(min_length=1)]
    n: PosInt


class FinishAction(Message):
    type: Literal["finish"] = "finish"


class GraphAnswer(Message):
    edges: list[tuple[VarName, VarName]] = []
    """Directed edges (cause, effect). Listing both directions of a pair means
    'adjacent, direction unknown' (SPEC.md section 7.2)."""
    confounded: list[tuple[VarName, VarName]] = []
    """Unordered pairs with a hidden common cause (L2+ only)."""


class DecideAnswer(Message):
    option_id: Identifier


class AnswerAction(Message):
    type: Literal["answer"] = "answer"
    question_id: Identifier
    value: FiniteFloat | GraphAnswer | DecideAnswer


class SubmitAction(Message):
    type: Literal["submit"] = "submit"


Action = Annotated[
    ObserveAction | ExperimentAction | FinishAction | AnswerAction | SubmitAction,
    Field(discriminator="type"),
]
ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


# ---------------------------------------------------------------------- observations


class VariableSpec(Message):
    name: VarName
    label: str
    """Skin text shown to the agent; equals ``name`` for the anonymous skin."""
    range: tuple[FiniteFloat, FiniteFloat]
    """Allowed intervention values [lo, hi]; also the random baseline's answer range."""
    controllable: bool
    intervention_cost: NonNegFloat
    """Extra cost per unit for each experiment that sets this variable (0 at L1)."""


class CostSpec(Message):
    observe_per_unit: NonNegFloat
    experiment_per_unit: NonNegFloat
    invalid_action: NonNegFloat


class Limits(Message):
    max_n: PosInt
    max_explore_steps: PosInt
    max_exam_steps: PosInt


class ExamPlan(Message):
    """How many questions of each type the exam will contain (known from reset)."""

    graph: Count
    predict: Count
    counterfactual: Count
    decide: Count


class Status(Message):
    phase: Phase
    step: Count
    steps_remaining: Count
    budget_total: NonNegFloat
    budget_remaining: NonNegFloat


class ResetObservation(Message):
    type: Literal["reset"] = "reset"
    schema_version: str
    episode_id: Identifier
    level: Level
    skin: Skin
    variables: list[VariableSpec]
    costs: CostSpec
    limits: Limits
    exam_plan: ExamPlan
    goal: str
    status: Status


class UnitRecord(Message):
    unit_id: Identifier
    values: dict[VarName, FiniteFloat]


class Batch(Message):
    batch_id: Identifier
    kind: Literal["observe", "experiment"]
    do: Assignment
    """Empty for ``observe``."""
    n: PosInt
    cost: NonNegFloat
    units: list[UnitRecord]


class DataObservation(Message):
    type: Literal["data"] = "data"
    status: Status
    batch: Batch


class ErrorCode(StrEnum):
    MALFORMED = "malformed"
    WRONG_PHASE = "wrong_phase"
    UNKNOWN_VARIABLE = "unknown_variable"
    NOT_CONTROLLABLE = "not_controllable"
    OUT_OF_RANGE = "out_of_range"
    BAD_N = "bad_n"
    OVER_BUDGET = "over_budget"
    UNKNOWN_QUESTION = "unknown_question"
    ALREADY_ANSWERED = "already_answered"
    WRONG_ANSWER_TYPE = "wrong_answer_type"
    INVALID_OPTION = "invalid_option"


class ErrorInfo(Message):
    code: ErrorCode
    message: str
    """Built from a fixed template; may quote only the agent's own input and public facts."""
    cost_charged: NonNegFloat


class ErrorObservation(Message):
    type: Literal["error"] = "error"
    status: Status
    error: ErrorInfo


class GraphQuestion(Message):
    type: Literal["graph"] = "graph"
    question_id: Identifier
    variables: list[VarName]
    ask_confounded: bool


class PredictQuestion(Message):
    type: Literal["predict"] = "predict"
    question_id: Identifier
    do: Annotated[Assignment, Field(min_length=1)]
    target: VarName


class CounterfactualQuestion(Message):
    type: Literal["counterfactual"] = "counterfactual"
    question_id: Identifier
    unit: UnitRecord
    """A fresh observational unit drawn by the exam (never one of the agent's own units)."""
    do: Annotated[Assignment, Field(min_length=1)]
    target: VarName


class DecideOption(Message):
    option_id: Identifier
    do: Annotated[Assignment, Field(min_length=1)]
    cost: NonNegFloat


class DecideQuestion(Message):
    type: Literal["decide"] = "decide"
    question_id: Identifier
    target: VarName
    objective: Literal["maximize", "minimize"]
    options: Annotated[list[DecideOption], Field(min_length=2)]
    cost_limit: NonNegFloat


Question = Annotated[
    GraphQuestion | PredictQuestion | CounterfactualQuestion | DecideQuestion,
    Field(discriminator="type"),
]


class ExamObservation(Message):
    type: Literal["exam"] = "exam"
    status: Status
    reason: Literal["finished", "step_limit"]
    questions: list[Question]


class AnswerAckObservation(Message):
    type: Literal["answer_ack"] = "answer_ack"
    status: Status
    question_id: Identifier
    unanswered: list[Identifier]


class EndObservation(Message):
    type: Literal["end"] = "end"
    status: Status
    reason: Literal["submitted", "all_answered", "step_limit"]
    unanswered: list[Identifier]


Observation = Annotated[
    ResetObservation
    | DataObservation
    | ErrorObservation
    | ExamObservation
    | AnswerAckObservation
    | EndObservation,
    Field(discriminator="type"),
]
OBSERVATION_ADAPTER: TypeAdapter[Observation] = TypeAdapter(Observation)


# ------------------------------------------------------------------------ scorecard


class GraphScore(Message):
    precision: UnitInterval
    recall: UnitInterval
    f1: UnitInterval
    shd: Count
    random_f1: UnitInterval
    random_shd: NonNegFloat
    confounded_f1: UnitInterval | None
    skill: FiniteFloat | None
    points: UnitInterval | None


class ErrorTypeScore(Message):
    """predict or counterfactual: normalised absolute errors (SPEC.md section 7.3)."""

    n_questions: Count
    n_answered: Count
    n_scored: Count
    mean_error: NonNegFloat | None
    random_error: NonNegFloat | None
    oracle_error: NonNegFloat | None
    skill: FiniteFloat | None
    points: UnitInterval | None


class DecideScore(Message):
    n_questions: Count
    n_answered: Count
    n_scored: Count
    mean_regret: NonNegFloat | None
    random_regret: NonNegFloat | None
    skill: FiniteFloat | None
    points: UnitInterval | None


class BudgetUse(Message):
    spent: NonNegFloat
    total: NonNegFloat
    fraction: UnitInterval
    observe_units: Count
    experiment_units: Count
    invalid_actions: Count


class QuestionResult(Message):
    question_id: Identifier
    question_type: QuestionType
    answered: bool
    scored: bool
    error: NonNegFloat | None
    """Normalised error (predict, counterfactual), regret (decide) or SHD (graph)."""
    skill: FiniteFloat | None


class Scorecard(Message):
    """Returned to the harness at episode end. Contains no ground truth (SPEC.md section 10)."""

    type: Literal["scorecard"] = "scorecard"
    schema_version: str
    episode_id: Identifier
    graph: GraphScore | None
    predict: ErrorTypeScore | None
    counterfactual: ErrorTypeScore | None
    decide: DecideScore | None
    budget: BudgetUse
    reward: UnitInterval
    reward_weights: dict[QuestionType, NonNegFloat]
    questions: list[QuestionResult]


EXAMPLE_MODELS: dict[str, type[BaseModel]] = {
    cls.__name__: cls
    for cls in (
        ObserveAction,
        ExperimentAction,
        FinishAction,
        AnswerAction,
        SubmitAction,
        ResetObservation,
        DataObservation,
        ErrorObservation,
        ExamObservation,
        AnswerAckObservation,
        EndObservation,
        Scorecard,
    )
}
"""Models whose JSON examples in docs/SPEC.md are checked by tests/test_spec_examples.py."""
