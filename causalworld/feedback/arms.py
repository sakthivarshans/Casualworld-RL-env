"""Feedback arms A-F: none, score, diagnosis, procedure, replay, placebo (SPEC §7)."""
"""Feedback messages for arms A-F and note handling (SPEC section 9.4).

``build_feedback`` is the only function that turns harness-side analysis into something the
agent sees. What each arm shows:

* A: nothing but the note request.
* B: the agent-facing scorecard (per-type aggregates; its ``questions`` list is empty, D12).
* C: B plus a diagnosis naming the mistake type and the claim's two variables.
* D: B plus the fixed procedure text, identical for every world.
* E: B plus the replay panel (rerun or reanalysis).
* F: B plus a placebo panel of identical format.

No message names its arm (D6).
"""

from __future__ import annotations

from dataclasses import dataclass

from causalworld.episode.engine import Trajectory
from causalworld.episode.schemas import CostSpec, Scorecard
from causalworld.feedback.claims import Classification, classify
from causalworld.feedback.replay import replay_for
from causalworld.feedback.schemas import (
    NOTE_MAX_CHARS,
    NOTE_MAX_WORDS,
    Diagnosis,
    FeedbackArm,
    FeedbackLogRecord,
    FeedbackMessage,
    MistakeType,
    NoteRequest,
)

# matches SPEC §7 blockquote exactly (arm D)
PROCEDURE = "\n".join(
    [
        "1. To learn whether A affects B, set A yourself; co-variation in observed data does not "
        "show direction.",
        "2. Compare at least two settings of A far apart, with every other variable you set held "
        "at the same values in both.",
        "3. To tell a direct effect from one that passes through other variables, also hold those "
        "other variables fixed. If B still moves with A, the effect is direct.",
        "4. Use enough units per setting that the difference in means is large compared with its "
        "standard error, about sd·√(2/n).",
        "5. Before answering, check each claim against a controlled comparison in your own data.",
        "6. A variable that does not change when you set A is not affected by A.",
    ]
)
"""Arm D, verbatim from SPEC section 9.4 (a test checks they match)."""

MISTAKE_WORDS = {
    MistakeType.NEVER_TESTED: "never tested",
    MistakeType.UNCONTROLLED: "tested without control",
    MistakeType.UNDERPOWERED: "underpowered",
    MistakeType.UNRESOLVED: "tested, but the result was inconclusive",
    MistakeType.MISREAD: "had the evidence but misread it",
}

MISTAKE_SENTENCE = {
    MistakeType.NEVER_TESTED: "You never set {x} in an experiment.",
    MistakeType.UNCONTROLLED: (
        "You set {x}, but never compared two settings of {x} with the other relevant variables "
        "held at the same values."
    ),
    MistakeType.UNDERPOWERED: (
        "You compared settings of {x}, but with too few units to see an effect on {y} reliably."
    ),
    MistakeType.UNRESOLVED: (
        "You ran a well-sized controlled comparison of {x}, but its result did not settle the "
        "question."
    ),
    MistakeType.MISREAD: (
        "Your own controlled comparison of {x} already pointed to the right answer about {y}."
    ),
}


def diagnosis_text(c: Classification) -> str:
    if c.claim is None:
        return "No question lost much. No important mistake was found."
    x, y = c.claim.x, c.claim.y
    return (
        f"Your largest loss was on question {c.claim.question_id} (about {x} and {y}). "
        f"Mistake type: {MISTAKE_WORDS[c.mistake]}. " + MISTAKE_SENTENCE[c.mistake].format(x=x, y=y)
    )


def agent_scorecard(card: Scorecard) -> Scorecard:
    """The copy shown to agents: per-type aggregates only (D12)."""
    return card.model_copy(update={"questions": []})


@dataclass(frozen=True)
class Feedback:
    message: FeedbackMessage
    classification: Classification
    replay_cost_matched: bool | None


# public entry point: used by the pilot runner
def build_feedback(
    arm: FeedbackArm,
    traj: Trajectory,
    scorecard: Scorecard,
    current_note: str,
    costs: CostSpec,
) -> Feedback:
    c = classify(traj)
    show_score = arm != FeedbackArm.NONE
    diagnosis = None
    if arm == FeedbackArm.DIAGNOSIS:
        qid = c.claim.question_id if c.claim else "q1"
        diagnosis = Diagnosis(question_id=qid, mistake=c.mistake, text=diagnosis_text(c))
    replay = None
    if arm in (FeedbackArm.REPLAY, FeedbackArm.PLACEBO):
        replay = replay_for(traj.world, c, traj.batches, costs, placebo=arm == FeedbackArm.PLACEBO)
    message = FeedbackMessage(
        episode_id=traj.episode_id,
        scorecard=agent_scorecard(scorecard) if show_score else None,
        diagnosis=diagnosis,
        procedure=PROCEDURE if arm == FeedbackArm.PROCEDURE else None,
        replay=replay.panel if replay else None,
        note_request=NoteRequest(current_note=current_note),
    )
    return Feedback(message, c, replay.cost_matched if replay else None)


def truncate_note(text: str) -> tuple[str, bool]:
    """Cut a note to the word and character limits; report whether anything was cut."""
    words = text.split()
    cut = words[:NOTE_MAX_WORDS]
    out = " ".join(cut) if len(words) > NOTE_MAX_WORDS else text.strip()
    if len(out) > NOTE_MAX_CHARS:
        out = out[:NOTE_MAX_CHARS].rsplit(" ", 1)[0]
    return out, out != text.strip()


def log_record(
    run_id: str, arm: FeedbackArm, fb: Feedback, note_before: str, note_after: str
) -> FeedbackLogRecord:
    c = fb.classification
    return FeedbackLogRecord(
        episode_id=fb.message.episode_id,
        run_id=run_id,
        arm=arm,
        mistake=c.mistake,
        question_id=c.claim.question_id if c.claim else None,
        replay_cost_matched=fb.replay_cost_matched,
        message=fb.message,
        note_before=note_before,
        note_after=note_after,
    )
