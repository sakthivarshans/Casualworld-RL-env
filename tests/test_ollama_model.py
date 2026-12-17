"""The Ollama adapter, with the HTTP call replaced by a fake (no server needed)."""

from __future__ import annotations

from typing import Any

from causalworld.agents.base import run_episode
from causalworld.agents.llm import LLMAgent
from causalworld.agents.ollama_model import OllamaChatModel
from causalworld.bench.model_check import SEED_BASE, check_worlds, summary
from causalworld.bench.pilot import held_out_worlds, train_worlds
from causalworld.episode.engine import CausalWorldEnv


class FakeOllama(OllamaChatModel):
    """Answers from a script; records every request body."""

    def __init__(self, replies: list[str], **kw: Any) -> None:
        super().__init__("fake:1b", **kw)
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []

    def post(self, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(body)
        text = self.replies.pop(0) if self.replies else '{"type": "submit"}'
        return {
            "message": {"role": "assistant", "content": text, "thinking": "hidden"},
            "done_reason": "stop",
            "prompt_eval_count": 100,
            "prompt_eval_cached_count": 40,
            "eval_count": 7,
        }


def test_request_body_is_deterministic_and_carries_the_system_prompt() -> None:
    m = FakeOllama([], seed=3, num_ctx=4096)
    body = m.request_body("SYS", [{"role": "user", "content": "hi"}])
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    assert body["options"]["temperature"] == 0
    assert body["options"]["seed"] == 3
    assert body["options"]["num_ctx"] == 4096
    assert body["stream"] is False
    assert "think" not in body
    assert FakeOllama([], think=False).request_body("S", [])["think"] is False


def test_completion_maps_usage_and_drops_thinking_from_history() -> None:
    m = FakeOllama(['{"type": "finish"}'])
    c = m.complete("S", [{"role": "user", "content": "x"}])
    assert c.text == c.content == '{"type": "finish"}'
    assert (c.input_tokens, c.output_tokens, c.cache_read_tokens) == (100, 7, 40)
    assert c.stop_reason == "stop"


def test_a_full_context_window_is_flagged() -> None:
    c = FakeOllama(["x"], num_ctx=100).complete("S", [])
    assert c.stop_reason == "context_full"


def test_full_episode_through_the_agent() -> None:
    replies = ['{"type": "observe", "n": 10}', '{"type": "finish"}']
    model = FakeOllama(replies)
    env = CausalWorldEnv()
    agent = LLMAgent(model)
    run_episode(env, agent, 5)
    assert env.done
    assert agent.usage.calls == len(model.bodies) == 3
    assert all(m["role"] in {"user", "assistant"} for m in agent.messages)
    assert all(isinstance(m["content"], str) for m in agent.messages)


def test_check_worlds_never_touch_pilot_worlds() -> None:
    check = {s for s, _ in check_worlds(200)}
    pilot = {s for s, _ in held_out_worlds(1000)}
    for run in range(5):
        pilot |= {s for s, _ in train_worlds(run, 100)}
    assert min(check) == SEED_BASE
    assert not check & pilot


def test_summary_reports_protocol_figures() -> None:
    row = {
        "seed": 1,
        "agent": "m",
        "graph": 0.5,
        "predict": None,
        "counterfactual": 0.0,
        "decide": 1.0,
        "composite": 0.4,
        "calls": 10,
        "parse_failures": 1,
        "invalid_actions": 2,
        "context_full": 0,
        "seconds": 60.0,
    }
    out = summary([row])
    assert out["m"]["mean_skill"]["predict"] is None
    assert out["m"]["protocol"]["parse_failure_rate"] == 0.1
    assert out["m"]["protocol"]["minutes_per_episode"] == 1.0

def test_think_on_adds_field_to_body() -> None:
    from causalworld.agents.ollama_model import OllamaChatModel
    m = OllamaChatModel("q:1b", think=True)
    body = m.request_body("S", [])
    assert body.get("think") is True

def test_think_default_omits_field() -> None:
    from causalworld.agents.ollama_model import OllamaChatModel
    m = OllamaChatModel("q:1b")
    body = m.request_body("S", [])
    assert "think" not in body

def test_check_worlds_seed_range_is_outside_pilot() -> None:
    from causalworld.bench.model_check import check_worlds, SEED_BASE
    worlds = check_worlds(50)
    assert all(s >= SEED_BASE for s, _ in worlds)
    assert len(worlds) == 50

def test_context_full_rate_in_summary() -> None:
    from causalworld.bench.model_check import summary
    row = {
        "seed": 1, "agent": "m", "graph": 0.0, "predict": None, "counterfactual": None,
        "decide": None, "composite": 0.0, "calls": 10, "parse_failures": 0,
        "invalid_actions": 0, "context_full": 3, "seconds": 10.0,
    }
    out = summary([row])
    assert out["m"]["protocol"]["context_full_rate"] == 0.3

def test_default_num_ctx_is_32768() -> None:
    from causalworld.agents.ollama_model import DEFAULT_NUM_CTX, OllamaChatModel
    assert DEFAULT_NUM_CTX == 32_768
    m = OllamaChatModel("q:1b")
    assert m.num_ctx == 32_768
