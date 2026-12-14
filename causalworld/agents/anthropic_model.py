"""``ChatModel`` adapter for the Claude API (optional extra: ``pip install causalworld[llm]``).

Choices made for the study, not for convenience:

* No server-side refusal fallback. A fallback would silently switch to a different model in the
  middle of an episode, which would mix models within one arm. A refusal is instead recorded
  (``stop_reason == "refusal"``) and the empty reply becomes a malformed action.
* The full assistant content (thinking blocks included) goes back into the history unchanged, as
  the API requires for multi-turn conversations with thinking.
* Automatic prompt caching (top-level ``cache_control``) is on: each call resends the growing
  episode transcript, so cache reads make most of the input cheap.
* Effort is set explicitly, because defaults differ between models.
"""

from __future__ import annotations

from typing import Any

from causalworld.agents.llm import Completion

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicChatModel:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        max_tokens: int = 16_000,
        client: Any = None,
    ) -> None:
        if client is None:
            import anthropic  # optional dependency, imported only when used

            client = anthropic.Anthropic()
        self.client = client
        self.name = model  # used in logs and cost accounting
        self.effort = effort
        self.max_tokens = max_tokens

    def complete(self, system: str, messages: list[dict[str, Any]]) -> Completion:
        response = self.client.messages.create(
            model=self.name,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        text = ""
        if response.stop_reason != "refusal":
            text = "".join(b.text for b in response.content if b.type == "text")
        u = response.usage
        return Completion(
            text=text,
            content=response.content,
            input_tokens=int(u.input_tokens or 0),
            output_tokens=int(u.output_tokens or 0),
            cache_read_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
            stop_reason=str(response.stop_reason),
        )
