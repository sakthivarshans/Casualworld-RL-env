"""Structural behaviour of the wire schemas: round trips and rejection of malformed input."""

import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from causalworld.episode.schemas import (
    ACTION_ADAPTER,
    AnswerAction,
    DecideAnswer,
    ExperimentAction,
    GraphAnswer,
    ObserveAction,
)
from causalworld.feedback.schemas import NOTE_MAX_CHARS, NoteMessage

names = st.from_regex(r"[A-Za-z][A-Za-z0-9_]{0,10}", fullmatch=True)
finite = st.floats(allow_nan=False, allow_infinity=False, width=64)


def test_brief_examples_parse() -> None:
    exp = ACTION_ADAPTER.validate_json(
        '{"type": "experiment", "do": {"X1": 2.0, "X2": 0.0}, "n": 20}'
    )
    assert isinstance(exp, ExperimentAction)
    assert exp.do == {"X1": 2.0, "X2": 0.0}
    ans = ACTION_ADAPTER.validate_json('{"type": "answer", "question_id": "q3", "value": 4.7}')
    assert isinstance(ans, AnswerAction)
    assert ans.value == 4.7


@given(do=st.dictionaries(names, finite, min_size=1, max_size=6), n=st.integers(1, 10_000))
def test_experiment_round_trip(do: dict[str, float], n: int) -> None:
    action = ExperimentAction(do=do, n=n)
    assert ACTION_ADAPTER.validate_json(action.model_dump_json()) == action


def test_answer_value_variants() -> None:
    graph = ACTION_ADAPTER.validate_python(
        {"type": "answer", "question_id": "q1", "value": {"edges": [["X1", "X2"]]}}
    )
    assert isinstance(graph, AnswerAction)
    assert graph.value == GraphAnswer(edges=[("X1", "X2")])
    decide = ACTION_ADAPTER.validate_python(
        {"type": "answer", "question_id": "q9", "value": {"option_id": "o2"}}
    )
    assert isinstance(decide, AnswerAction)
    assert decide.value == DecideAnswer(option_id="o2")


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "observe", "n": 0},
        {"type": "observe", "n": 5, "extra": 1},
        {"type": "observe"},
        {"type": "experiment", "do": {}, "n": 3},
        {"type": "experiment", "do": {"X1": float("nan")}, "n": 3},
        {"type": "experiment", "do": {"X1": float("inf")}, "n": 3},
        {"type": "experiment", "do": {"1bad": 1.0}, "n": 3},
        {"type": "answer", "question_id": "q1", "value": float("nan")},
        {"type": "answer", "question_id": "q1", "value": {"wrong": 1}},
        {"type": "teleport"},
        {"n": 3},
    ],
)
def test_malformed_actions_rejected(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python(payload)


def test_non_json_rejected() -> None:
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_json("not json")


def test_messages_are_immutable() -> None:
    action = ObserveAction(n=3)
    with pytest.raises(ValidationError):
        action.n = 4  # type: ignore[misc]


def test_note_length_cap() -> None:
    NoteMessage(text="x" * NOTE_MAX_CHARS)
    with pytest.raises(ValidationError):
        NoteMessage(text="x" * (NOTE_MAX_CHARS + 1))


def test_json_schema_exports() -> None:
    schema = ACTION_ADAPTER.json_schema()
    assert json.dumps(schema)  # serialisable for non-Python agents


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "observe", "n": True},
        {"type": "observe", "n": "3"},
        {"type": "answer", "question_id": "q1", "value": True},
        {"type": "answer", "question_id": "q1", "value": "4.7"},
        {"type": "experiment", "do": {"X1": "2"}, "n": 3},
    ],
)
def test_no_silent_coercion(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python(payload)


def test_int_accepted_as_float() -> None:
    action = ACTION_ADAPTER.validate_json('{"type": "answer", "question_id": "q1", "value": 4}')
    assert isinstance(action, AnswerAction)
    assert action.value == 4.0

def test_package_version_is_set() -> None:
    import causalworld
    assert causalworld.__version__ == "0.1.0"
