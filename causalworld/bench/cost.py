"""Cost estimate for LLM runs, made before any paid call (brief section 10).

Context sizes are measured, not guessed: baseline agents play real episodes, and every
observation is rendered exactly as ``LLMAgent`` would send it. Two things cannot be measured
without paying, so they are given as explicit ranges:

* output tokens per call (thinking plus the visible reply), low / mid / high;
* characters per token for these messages (mostly numbers and JSON), 2.5 to 3.5.

Two further assumptions are reported as separate scenarios, not hidden in one number:

* **context retention.** On Claude Opus 5.5 and Sonnet 5.5 thinking cannot be turned off, and
  the thinking blocks of earlier turns are passed back and count as input. So each call's whole
  output stays in the context (``retain="all"``). ``retain="visible"`` keeps only about 120 tokens
  of each reply, which is right only when no thinking is passed back.
* **calls per episode.** ``measured``: as many calls as baseline agents make. ``cap``: the step
  limits (40 explore, 30 exam) plus the note call, the most an episode can take.

Each call is assumed to read the previous conversation from the prompt cache and write the new
part to it (automatic caching, ``causalworld/agents/anthropic_model.py``). Prices are USD per
million tokens, from the Claude API model table (cached 2026-11-03); check them before a run.

    python -m causalworld.bench.cost
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from causalworld.agents.base import run_episode
from causalworld.agents.baselines import ExperimentalAgent, RandomAgent
from causalworld.agents.llm import NOTE_INSTRUCTION, SYSTEM_PROMPT, render_observation
from causalworld.episode.engine import CausalWorldEnv
from causalworld.feedback.arms import build_feedback
from causalworld.feedback.schemas import FeedbackArm


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float  # 5-minute cache: 1.25 x input


# Prices are USD per million tokens; source: https://www.anthropic.com/pricing
PRICES = {
    "claude-opus-5-5": Price(4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, 0.125),  # cache read assumed 0.1 x input
}
OUTPUT_PER_CALL = {"low": 400, "mid": 1_000, "high": 2_500}
VISIBLE_REPLY_TOKENS = 120
"""Tokens of each earlier reply that stay in the context (the JSON action and a little prose)."""
CHARS_PER_TOKEN = (2.5, 3.5)


@dataclass(frozen=True)
class EpisodeShape:
    """Character counts of what each call sends: the new user message per call."""

    new_chars: tuple[int, ...]


def episode_shapes(seeds: range, agent: str) -> list[EpisodeShape]:
    out = []
    for seed in seeds:
        env = CausalWorldEnv()
        a = RandomAgent(seed) if agent == "random" else ExperimentalAgent(seed=seed)
        res = run_episode(env, a, seed, keep_transcript=True)
        fb = build_feedback(
            FeedbackArm.REPLAY, env.trajectory(), res.scorecard, "", env.config.costs
        )
        new = [len(render_observation(obs)) for obs, _ in res.transcript]
        note_turn = len(fb.message.model_dump_json()) + len(NOTE_INSTRUCTION) + 200
        out.append(EpisodeShape((*new, note_turn)))
    return out


def capped(shape: EpisodeShape, explore_steps: int = 40, exam_steps: int = 30) -> EpisodeShape:
    """The same message sizes stretched to the step caps: the most calls an episode can take."""
    first, *rest, note = shape.new_chars
    body = rest or [first]
    mean = sum(body) / len(body)
    return EpisodeShape((first, *([int(mean)] * (explore_steps + exam_steps - 1)), note))


def episode_tokens(
    shape: EpisodeShape, chars_per_token: float, out_per_call: int, retain: str = "all"
) -> dict[str, float]:
    kept = out_per_call if retain == "all" else VISIBLE_REPLY_TOKENS
    system = len(SYSTEM_PROMPT) / chars_per_token + 400  # plus a note of up to ~400 tokens
    cached = 0.0
    read = write = fresh = 0.0
    for chars in shape.new_chars:
        new = chars / chars_per_token
        if cached == 0:
            write += system + new
            cached = system + new
        else:
            read += cached
            write += new + kept
            cached += new + kept
    return {
        "calls": len(shape.new_chars),
        "cache_read": read,
        "cache_write": write,
        "input": fresh,
        "output": out_per_call * len(shape.new_chars),
    }


def usd(tokens: dict[str, float], price: Price) -> float:
    return (
        tokens["cache_read"] * price.cache_read
        + tokens["cache_write"] * price.cache_write
        + tokens["input"] * price.input
        + tokens["output"] * price.output
    ) / 1e6


@dataclass(frozen=True)
class PilotSize:
    arms: int = 5
    runs: int = 3
    train_worlds: int = 10
    test_worlds: int = 50
    baseline_reps: int = 2

    @property
    def episodes(self) -> int:
        per_run = self.train_worlds + self.test_worlds
        return self.arms * self.runs * per_run + self.baseline_reps * self.test_worlds


def estimate(size: PilotSize | None = None, seeds: range = range(40)) -> dict[str, object]:
    """USD for a run, per model, output level and scenario: [low, high] over the
    characters-per-token range and the two baseline agents' episode shapes."""
    size = size or PilotSize()
    shapes = {a: episode_shapes(seeds, a) for a in ("experimental", "random")}
    calls = {a: float(np.mean([len(s.new_chars) for s in v])) for a, v in shapes.items()}
    scenarios = {
        "measured_calls_visible_only": ("measured", "visible"),
        "measured_calls_thinking_kept": ("measured", "all"),
        "step_cap_calls_thinking_kept": ("cap", "all"),
    }
    table: dict[str, dict[str, dict[str, list[int]]]] = {}
    for model, price in PRICES.items():
        table[model] = {}
        for level, out in OUTPUT_PER_CALL.items():
            table[model][level] = {}
            for name, (calls_mode, retain) in scenarios.items():
                per_episode = []
                for cpt in CHARS_PER_TOKEN:
                    for v in shapes.values():
                        eps = [capped(s) if calls_mode == "cap" else s for s in v]
                        toks = [episode_tokens(s, cpt, out, retain) for s in eps]
                        per_episode.append(float(np.mean([usd(k, price) for k in toks])))
                total = [min(per_episode) * size.episodes, max(per_episode) * size.episodes]
                table[model][level][name] = [round(x) for x in total]
    return {
        "size": size.__dict__ | {"episodes": size.episodes},
        "mean_calls_per_episode": calls,
        "usd_total_range": table,
    }


def calibration(episodes: int = 20) -> dict[str, object]:
    """The same table for a small calibration run that measures real token use first."""
    size = PilotSize(arms=1, runs=1, train_worlds=0, test_worlds=episodes, baseline_reps=0)
    return estimate(size)


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps({"pilot": estimate(), "calibration": calibration()}, indent=1))
