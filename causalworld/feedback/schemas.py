# Schemas for all feedback messages exchanged between the harness and the agent.
"""Wire schemas for the feedback module (docs/SPEC.md section 9). Data definitions only.

The agent-facing ``FeedbackMessage`` deliberately carries no arm label: an agent must not be
able to tell a placebo replay (arm F) from a real one (arm E) by anything but its content.
The arm is recorded by the harness in ``FeedbackLogRecord``.
"""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from causalworld.episode.schemas import (
    Assignment,
    Batch,
    FiniteFloat,
    Identifier,
    Message,
    NonNegFloat,
    PosInt,
    Scorecard,
    VarName,
)

NOTE_MAX_WORDS = 300
NOTE_MAX_CHARS = 2400


class FeedbackArm(StrEnum):
    NONE = "A"
    SCORE = "B"
    DIAGNOSIS = "C"
    PROCEDURE = "D"
    REPLAY = "E"
    PLACEBO = "F"


class MistakeType(StrEnum):
    NEVER_TESTED = "never_tested"
    UNCONTROLLED = "uncontrolled"
    UNDERPOWERED = "underpowered"
    UNRESOLVED = "unresolved"
    MISREAD = "misread"
    NO_IMPORTANT_MISTAKE = "none"


class Diagnosis(Message):
    question_id: Identifier
    mistake: MistakeType
    text: str
    """Fixed template; names only the question's own variables (SPEC.md section 9.4)."""


class ComparisonGroup(Message):
    label: str
    do: Assignment
    n: PosInt
    mean: FiniteFloat
    sd: NonNegFloat


class Comparison(Message):
    target: VarName
    groups: Annotated[list[ComparisonGroup], Field(min_length=2, max_length=2)]
    difference: FiniteFloat
    standard_error: NonNegFloat


class ReplayPanel(Message):
    kind: Literal["rerun", "reanalysis"]
    question_id: Identifier
    agent_batches: list[Batch]
    """The agent's own batch(es) the replay is shown beside."""
    replay_batches: list[Batch]
    """``rerun``: the agent's own unit ids (same noise) under the settling design, one batch per
    arm of the design, at equal total cost. Empty for ``reanalysis``."""
    comparison: Comparison | None
    """``reanalysis``: a contrast computed from the agent's own data only."""


class NoteRequest(Message):
    max_words: PosInt = NOTE_MAX_WORDS
    max_chars: PosInt = NOTE_MAX_CHARS
    current_note: str


class FeedbackMessage(Message):
    """Sent to the agent after an episode in training. Fields absent for an arm are null."""

    type: Literal["feedback"] = "feedback"
    episode_id: Identifier
    scorecard: Scorecard | None
    diagnosis: Diagnosis | None
    procedure: str | None
    replay: ReplayPanel | None
    note_request: NoteRequest


class NoteMessage(Message):
    type: Literal["note"] = "note"
    text: Annotated[str, Field(max_length=NOTE_MAX_CHARS)]


class FeedbackLogRecord(Message):
    """Harness-side log line: never shown to the agent."""

    type: Literal["feedback_log"] = "feedback_log"
    episode_id: Identifier
    run_id: Identifier
    arm: FeedbackArm
    mistake: MistakeType
    question_id: Identifier | None
    replay_cost_matched: bool | None
    message: FeedbackMessage
    note_before: str
    note_after: str


EXAMPLE_MODELS: dict[str, type[BaseModel]] = {
    cls.__name__: cls for cls in (FeedbackMessage, NoteMessage, FeedbackLogRecord)
}
"""Models whose JSON examples in docs/SPEC.md are checked by tests/test_spec_examples.py."""
