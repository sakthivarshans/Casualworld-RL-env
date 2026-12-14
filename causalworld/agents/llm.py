"""A provider-agnostic LLM agent (brief Part 8, SPEC section 11).

The agent turns each observation into a chat message, asks a ``ChatModel`` for a reply, and reads
one JSON action out of that reply. Anything that can answer a list of chat messages can drive it:
``causalworld.agents.anthropic_model`` is one adapter; a scripted fake model is used in tests.

Design choices, all fixed here so every study arm shares them:

* The system prompt states the protocol only. It contains no causal advice: advice is what the
  feedback arms add, through the note (brief section 7).
* ``note`` (at most 300 words, ``causalworld.feedback.schemas.NOTE_MAX_WORDS``) is appended to the
  system prompt. It is the only thing carried between episodes.
* Data batches are shown as a compact table (one row per unit) instead of nested JSON. The
  numbers are exactly those the environment sent; only the layout changes, to save tokens.
* If no JSON object can be read from a reply, the raw text is sent as the action. The engine
  answers with a ``malformed`` error and charges for it, the same as for any other agent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from causalworld.agents.base import Json

SYSTEM_PROMPT = """\
You are an agent in a causal discovery environment. A hidden causal system links the variables.
You explore it by observing and by running experiments, then you answer an exam about it.

Every message you receive is one observation from the environment. Reply with exactly one action:
a single JSON object, and nothing else after it. You may think in prose first. The actions are:

  {"type": "observe", "n": 20}                              sample n units passively
  {"type": "experiment", "do": {"X1": 2.0, "X2": 0.0}, "n": 20}   set variables, sample n units
  {"type": "finish"}                                        end exploration, start the exam
  {"type": "answer", "question_id": "q1", "value": ...}     answer one exam question
  {"type": "submit"}                                        end the exam

Answer values: a number for predict and counterfactual questions; {"edges": [["X1", "X2"], ...]}
(cause first) for the graph question; {"option_id": "o1"} for decide questions.
Every action, including an invalid one, costs budget as the reset message explains.
Answers are final. Unanswered questions score zero.
"""

NOTE_HEADER = "\n\nYour own notes from earlier episodes:\n"

NOTE_INSTRUCTION = (
    "The episode is over. Above is the feedback on it. Write the note you will carry into your "
    "next episodes, replacing your current note: at most 300 words, in your own words, about how "
    "to do better. Reply with the note text only."
)

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass
class Completion:
    """One model reply. ``content`` is what goes back into the history (provider-specific)."""

    text: str
    content: Any
    input_tokens: int = 0
    cache_tokens: int = 0  # prompt cache read tokens
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: str = ""


class ChatModel(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict[str, Any]]) -> Completion:
        """Reply to a conversation whose last message is from the user."""
        ...


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    cache_tokens: int = 0  # prompt cache read tokens
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    parse_failures: int = 0
    stop_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        """Sum of input and output tokens across all calls."""
        return self.input_tokens + self.output_tokens

    def add(self, c: Completion) -> None:
        self.calls += 1
        self.input_tokens += c.input_tokens
        self.output_tokens += c.output_tokens
        self.cache_read_tokens += c.cache_read_tokens
        self.cache_write_tokens += c.cache_write_tokens
        self.stop_reasons[c.stop_reason] = self.stop_reasons.get(c.stop_reason, 0) + 1


def _balanced_objects(text: str) -> list[str]:
    """Every top-level ``{...}`` span in ``text``, respecting JSON strings."""
    spans, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append(text[start : i + 1])
    return spans


def parse_action(text: str) -> Json | None:
    """The last JSON object with a ``type`` field in ``text`` (fenced blocks first), or None."""
    candidates = [*_FENCE.findall(text), *_balanced_objects(text)]
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("type"), str):
            return obj
    return None


def render_observation(obs: Json) -> str:
    """The observation as the model sees it: JSON, with data batches as a compact table."""
    if obs.get("type") != "data":
        return json.dumps(obs, separators=(",", ":"))
    batch = obs["batch"]
    units = batch["units"]
    names = list(units[0]["values"]) if units else []
    head = {k: v for k, v in obs.items() if k != "batch"}
    head["batch"] = {k: v for k, v in batch.items() if k != "units"}
    lines = [json.dumps(head, separators=(",", ":")), "units:", ",".join(["unit_id", *names])]
    lines += [",".join([u["unit_id"], *(repr(u["values"][n]) for n in names)]) for u in units]
    return "\n".join(lines)


class LLMAgent:
    """``act(observation)`` backed by a chat model, with an optional carried-over note."""

    def __init__(self, model: ChatModel, note: str = "") -> None:
        self.model = model
        self.note = note.strip()
        self.usage = Usage()
        self.messages: list[dict[str, Any]] = []
        self.final: Json | None = None

    @property
    def system(self) -> str:
        return SYSTEM_PROMPT + (NOTE_HEADER + self.note if self.note else "")

    def act(self, observation: Json) -> Json | str:
        if observation.get("type") == "reset":
            self.messages = []
        self.messages.append({"role": "user", "content": render_observation(observation)})
        reply = self.model.complete(self.system, self.messages)
        self.usage.add(reply)
        self.messages.append({"role": "assistant", "content": reply.content})
        action = parse_action(reply.text)
        if action is None:
            self.usage.parse_failures += 1
            return reply.text
        return action

    def observe_end(self, observation: Json) -> None:
        self.final = observation
        self.messages.append({"role": "user", "content": render_observation(observation)})

    def write_note(self, feedback: Json) -> str:
        """Ask the model for its new note, in the same conversation as the episode it ran.

        The end observation (if any) and the feedback message are sent as one user turn. The
        reply text is the note; the harness truncates it to the limits and logs any truncation.
        """
        parts: list[str] = []
        if self.messages and self.messages[-1]["role"] == "user":
            parts.append(self.messages.pop()["content"])  # merge the end observation
        content = "\n\n".join(
            [*parts, json.dumps(feedback, separators=(",", ":")), NOTE_INSTRUCTION]
        )
        self.messages.append({"role": "user", "content": content})
        reply = self.model.complete(self.system, self.messages)
        self.usage.add(reply)
        self.messages.append({"role": "assistant", "content": reply.content})
        return reply.text.strip()
