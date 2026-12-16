"""Agent protocol and episode runner (SPEC §4, provider-agnostic)."""
"""The agent interface (brief Part 8): an agent is anything with ``act(observation) -> action``.

Observations and actions are plain JSON-compatible dicts (docs/SPEC.md sections 5 and 6), so an
agent can be a Python class, an LLM loop, or a process on the other side of a socket. Python
agents may subclass ``Agent`` for convenience, but any object with a matching ``act`` works.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from causalworld.episode.engine import CausalWorldEnv, observation_json
from causalworld.episode.schemas import Scorecard

Json = dict[str, Any]


@runtime_checkable
class Agent(Protocol):
    def act(self, observation: Json) -> Json | str:
        """Return the next action for this observation. A JSON string is also accepted."""
        ...


@dataclass
class EpisodeResult:
    scorecard: Scorecard
    transcript: list[tuple[Json, Json | str]] = field(default_factory=list)
    """(observation, action) pairs in order, as the agent saw and sent them."""
    episode_id: str = ""


def run_episode(
    env: CausalWorldEnv,
    agent: Agent,
    seed: int,
    *,
    family: str | None = None,
    salt: str | None = None,
    max_calls: int = 1_000,
    keep_transcript: bool = False,
    reset: Callable[[], Any] | None = None,
) -> EpisodeResult:
    """Run one episode of ``agent`` on the world for ``seed`` and return the harness scorecard."""
    kwargs: dict[str, Any] = {"family": family}
    if salt is not None:
        kwargs["salt"] = salt
    obs = reset() if reset is not None else env.reset(seed=seed, **kwargs)
    transcript: list[tuple[Json, Json | str]] = []
    for _ in range(max_calls):
        payload = observation_json(obs)
        action = agent.act(payload)
        if keep_transcript:
            transcript.append((payload, action))
        obs = env.step(action)
        if env.done:
            last = observation_json(obs)
            if hasattr(agent, "observe_end"):
                agent.observe_end(last)
            break
    else:
        raise RuntimeError("agent did not finish within max_calls")
    return EpisodeResult(
        scorecard=env.scorecard(), transcript=transcript, episode_id=env.episode_id
    )
