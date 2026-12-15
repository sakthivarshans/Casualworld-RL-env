"""Part 8: the LLM agent and its Claude adapter, driven by scripted fakes (no network, no cost)."""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from causalworld.agents.anthropic_model import AnthropicChatModel
from causalworld.agents.base import run_episode
from causalworld.agents.llm import (
    SYSTEM_PROMPT,
    Completion,
    LLMAgent,
    parse_action,
    render_observation,
)
from causalworld.episode.engine import CausalWorldEnv, observation_json


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"type": "finish"}', {"type": "finish"}),
        ('I will look first.\n{"type": "observe", "n": 20}', {"type": "observe", "n": 20}),
        ('```json\n{"type": "observe", "n": 5}\n```', {"type": "observe", "n": 5}),
        (
            'Not {"type": "finish"} yet; instead {"type": "experiment", "do": {"X1": 1.0}, "n": 3}',
            {"type": "experiment", "do": {"X1": 1.0}, "n": 3},
        ),
        (
            '{"type": "answer", "question_id": "q1", "value": {"edges": [["X1", "X2"]]}}',
            {"type": "answer", "question_id": "q1", "value": {"edges": [["X1", "X2"]]}},
        ),
        ('{"note": "a } inside a string"} then {"type": "submit"}', {"type": "submit"}),
    ],
)
def test_parse_action(text: str, expected: dict[str, Any]) -> None:
    assert parse_action(text) == expected


@pytest.mark.parametrize("text", ["", "I give up.", '{"n": 3}', "{not json}", "[1, 2]"])
def test_parse_action_rejects(text: str) -> None:
    assert parse_action(text) is None


def test_data_table_keeps_every_number_exactly() -> None:
    env = CausalWorldEnv()
    env.reset(seed=4)
    obs = observation_json(env.step({"type": "observe", "n": 30}))
    text = render_observation(obs)
    lines = text.splitlines()
    head = json.loads(lines[0])
    assert head["type"] == "data"
    assert "units" not in head["batch"]
    names = lines[2].split(",")[1:]
    rows = lines[3:]
    assert len(rows) == len(obs["batch"]["units"])
    for row, unit in zip(rows, obs["batch"]["units"], strict=True):
        uid, *vals = row.split(",")
        assert uid == unit["unit_id"]
        assert {n: float(v) for n, v in zip(names, vals, strict=True)} == unit["values"]
    # Other observations are plain JSON.
    assert json.loads(render_observation({"type": "x", "a": 1})) == {"type": "x", "a": 1}


class ScriptedModel:
    """Plays a fixed, sensible script by reading the last observation; one garbage reply."""

    name = "scripted"

    def __init__(self) -> None:
        self.systems: list[str] = []
        self.history_lengths: list[int] = []
        self.step = 0

    def complete(self, system: str, messages: list[dict[str, Any]]) -> Completion:
        self.systems.append(system)
        self.history_lengths.append(len(messages))
        self.step += 1
        last = messages[-1]["content"]
        first_line = json.loads(last.splitlines()[0])
        if first_line["type"] == "reset":
            self.ranges = {v["name"]: v["range"] for v in first_line["variables"]}
            self.queue: list[str] = []
            reply = 'Let me look.\n{"type": "observe", "n": 40}'
        elif self.step == 3:
            reply = "Hmm, I am not sure what to do."  # unparseable: costs one invalid action
        elif first_line["type"] in ("data", "error") and self.step < 5:
            reply = '{"type": "observe", "n": 40}'
        elif first_line["type"] in ("data", "error"):
            reply = '{"type": "finish"}'
        elif first_line["type"] == "exam":
            for q in first_line["questions"]:
                if q["type"] == "graph":
                    value: Any = {"edges": []}
                elif q["type"] == "decide":
                    value = {"option_id": q["options"][0]["option_id"]}
                else:
                    lo, hi = self.ranges[q["target"]]
                    value = (lo + hi) / 2
                self.queue.append(
                    json.dumps({"type": "answer", "question_id": q["question_id"], "value": value})
                )
            reply = self.queue.pop(0)
        else:
            reply = self.queue.pop(0) if self.queue else '{"type": "submit"}'
        return Completion(
            text=reply, content=reply, input_tokens=10, output_tokens=5, stop_reason="end_turn"
        )


def test_llm_agent_plays_a_full_episode() -> None:
    model = ScriptedModel()
    agent = LLMAgent(model, note="Hold other variables fixed.")
    env = CausalWorldEnv()
    card = run_episode(env, agent, seed=11).scorecard
    assert agent.final is not None
    assert agent.final["type"] == "end"
    assert card.budget.invalid_actions == 1
    assert agent.usage.parse_failures == 1
    assert agent.usage.calls == model.step
    assert agent.usage.input_tokens == 10 * model.step
    assert card.predict is not None
    assert card.predict.n_answered == card.predict.n_questions
    # The note is in the system prompt, and the protocol text carries no causal advice.
    assert model.systems[0].startswith(SYSTEM_PROMPT)
    assert model.systems[0].endswith("Hold other variables fixed.")
    for word in ("control", "confound", "hold", "randomi"):
        assert word not in SYSTEM_PROMPT.lower()
    # History grows by user + assistant per call.
    assert model.history_lengths[:3] == [1, 3, 5]


def test_reset_clears_history() -> None:
    model = ScriptedModel()
    agent = LLMAgent(model)
    run_episode(CausalWorldEnv(), agent, seed=1)
    model2_start = len(model.history_lengths)
    model.step = 0
    run_episode(CausalWorldEnv(), agent, seed=2)
    assert model.history_lengths[model2_start] == 1


def _fake_response(stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="Plan. "),
            SimpleNamespace(type="text", text='{"type": "finish"}'),
        ],
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=900,
            cache_creation_input_tokens=50,
        ),
    )


class FakeClient:
    def __init__(self, stop_reason: str = "end_turn") -> None:
        self.calls: list[dict[str, Any]] = []
        self.messages = self
        self.stop_reason = stop_reason

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return _fake_response(self.stop_reason)


def test_anthropic_adapter_request_and_reply() -> None:
    client = FakeClient()
    model = AnthropicChatModel(effort="high", client=client)
    out = model.complete("sys", [{"role": "user", "content": "{}"}])
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["system"] == "sys"
    assert call["output_config"] == {"effort": "high"}
    assert call["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in call
    assert "fallbacks" not in call
    assert out.text == 'Plan. {"type": "finish"}'
    assert parse_action(out.text) == {"type": "finish"}
    assert [b.type for b in out.content] == ["thinking", "text", "text"]
    assert (out.input_tokens, out.output_tokens) == (100, 20)
    assert (out.cache_read_tokens, out.cache_write_tokens) == (900, 50)


def test_anthropic_adapter_refusal_gives_empty_text() -> None:
    out = AnthropicChatModel(client=FakeClient("refusal")).complete("s", [])
    assert out.text == ""
    assert out.stop_reason == "refusal"

def test_usage_total_tokens_sums_input_and_output() -> None:
    from causalworld.agents.llm import Usage, Completion
    u = Usage()
    u.add(Completion(text="x", content="x", input_tokens=100, output_tokens=50))
    u.add(Completion(text="y", content="y", input_tokens=200, output_tokens=75))
    assert u.total_tokens == 425
