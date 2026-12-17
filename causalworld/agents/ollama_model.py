DEFAULT_NUM_CTX: int = 32_768  # 32K context window
"""``ChatModel`` adapter for open-weight models served locally by Ollama (``/api/chat``).

Uses only the standard library (``urllib``), so it adds no dependency. Ollama must be running
(``ollama serve``) with the model pulled (``ollama pull qwen2.5:3b``).

Choices made for the study:

* Temperature 0 and a fixed seed, so a run can be repeated on the same machine and build.
* ``think`` is sent only when set. Models whose template always thinks ignore ``think: false``.
  Separated thinking (``message.thinking``) is not put back into the history; the reply text is.
* Ollama silently drops the start of a prompt longer than its context window (``num_ctx``). That
  would hide the reset message, so a call whose prompt fills the window is marked
  ``stop_reason = "context_full"`` and counted by the caller instead of passing unnoticed.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from causalworld.agents.llm import Completion

DEFAULT_HOST = "http://localhost:11434"


class OllamaChatModel:
    def __init__(
        self,
        model: str = "qwen2.5:3b",
        host: str = DEFAULT_HOST,
        num_ctx: int = DEFAULT_NUM_CTX,
        max_tokens: int = 4_096,
        think: bool | None = None,
        seed: int = 0,
        timeout_s: float = 1_800.0,  # 30 min; large models can be slow
    ) -> None:
        self.name = model
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.think = think
        self.seed = seed
        self.timeout_s = timeout_s

    def request_body(self, system: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.name,
            "stream": False,
            "messages": [{"role": "system", "content": system}, *messages],
            "options": {
                "temperature": 0,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
            },
        }
        if self.think is not None:
            body["think"] = self.think
        return body

    def post(self, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        return out

    def complete(self, system: str, messages: list[dict[str, Any]]) -> Completion:
        data = self.post(self.request_body(system, messages))
        text = str(data.get("message", {}).get("content", ""))
        prompt = int(data.get("prompt_eval_count") or 0)
        output = int(data.get("eval_count") or 0)
        stop = str(data.get("done_reason") or "")
        if prompt + output >= self.num_ctx - 8:
            stop = "context_full"
        return Completion(
            text=text,
            content=text,
            input_tokens=prompt,
            output_tokens=output,
            cache_read_tokens=int(data.get("prompt_eval_cached_count") or 0),
            stop_reason=stop,
        )
