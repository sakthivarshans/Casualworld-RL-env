"""Free check of a local open-weight model before any study run.

Plays a few development-salt worlds with ``LLMAgent`` driven by an Ollama model, and the random,
correlational and experimental baselines on the same worlds. It answers two questions: does the
model keep to the protocol (valid JSON actions, no full context window), and does it score above
random? It uses the public dev salt and seeds outside every pilot range, so it never touches the
study's train or test worlds (brief: never tune the test set).

    python -m causalworld.bench.model_check --model qwen2.5:3b --episodes 10

Rows go to ``<out>/<model>.jsonl`` as each episode ends, with full transcripts beside them, so a
long run that is stopped keeps what it finished.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from causalworld.agents.base import run_episode
from causalworld.agents.llm import LLMAgent
from causalworld.agents.ollama_model import OllamaChatModel
from causalworld.bench.evaluate import evaluate_world
from causalworld.episode.engine import CausalWorldEnv
from causalworld.episode.scoring import composite_skill

# Seeds are outside both pilot train (100000*run+k) and test (0..n) ranges
SEED_BASE = 700_000  # outside the pilot's train (100,000 x run) and test (0..n) ranges
FAMILIES = ("chain", "fork", "collider", "mediator")
SKILLS = ("graph", "predict", "counterfactual", "decide", "composite")
BASELINES = ("random", "correlational", "experimental")


def check_worlds(n: int) -> list[tuple[int, str]]:
    return [(SEED_BASE + k, FAMILIES[k % len(FAMILIES)]) for k in range(n)]


def play(model: OllamaChatModel, seed: int, family: str) -> tuple[dict[str, Any], list[Any]]:
    env = CausalWorldEnv()
    agent = LLMAgent(model)
    start = time.perf_counter()
    card = run_episode(env, agent, seed, family=family).scorecard
    u = agent.usage
    errors: dict[str, int] = {}
    for event in env.trajectory().events:
        if event["kind"] == "error":
            errors[event["code"]] = errors.get(event["code"], 0) + 1
    row = {
        "seed": seed,
        "family": family,
        "agent": model.name,
        "graph": card.graph.skill if card.graph else None,
        "predict": card.predict.skill if card.predict else None,
        "counterfactual": card.counterfactual.skill if card.counterfactual else None,
        "decide": card.decide.skill if card.decide else None,
        "composite": composite_skill(card),
        "budget_fraction": card.budget.fraction,
        "invalid_actions": card.budget.invalid_actions,
        "calls": u.calls,
        "parse_failures": u.parse_failures,
        "context_full": u.stop_reasons.get("context_full", 0),
        "stop_reasons": u.stop_reasons,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "errors": errors,
        "seconds": round(time.perf_counter() - start, 1),
    }
    return row, agent.messages


def summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"episodes": len({(r["seed"], r["agent"]) for r in rows})}
    for name in sorted({r["agent"] for r in rows}):
        mine = [r for r in rows if r["agent"] == name]
        means: dict[str, float | None] = {}
        for m in SKILLS:
            vals = [r[m] for r in mine if r.get(m) is not None]
            means[m] = round(float(np.mean(vals)), 3) if vals else None
        out[name] = {"n": len(mine), "mean_skill": means}
        if "calls" in mine[0]:
            calls = sum(r["calls"] for r in mine)
            out[name]["protocol"] = {
                "calls": calls,
                "parse_failure_rate": round(sum(r["parse_failures"] for r in mine) / calls, 3),
                "invalid_actions_per_episode": round(
                    float(np.mean([r["invalid_actions"] for r in mine])), 2
                ),
                "context_full_calls": sum(r["context_full"] for r in mine),
                "context_full_rate": round(sum(r["context_full"] for r in mine) / max(1, sum(r["calls"] for r in mine)), 4),
                "minutes_per_episode": round(float(np.mean([r["seconds"] for r in mine])) / 60, 1),
            }
    return out


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5:3b")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--num-ctx", type=int, default=32_768)
    p.add_argument("--think", choices=("on", "off", "default"), default="default")
    p.add_argument("--out", type=Path, default=Path("results/open_model_check"))
    a = p.parse_args(argv)
    think = {"on": True, "off": False, "default": None}[a.think]
    model = OllamaChatModel(a.model, num_ctx=a.num_ctx, think=think)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.model.replace(":", "_").replace("/", "_")
    rows_path, tx_path = a.out / f"{stem}.jsonl", a.out / f"{stem}.transcripts.jsonl"
    rows_path.write_text("", encoding="utf-8")
    tx_path.write_text("", encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for seed, family in check_worlds(a.episodes):
        rows.extend(evaluate_world((seed, BASELINES, family)))
        row, messages = play(model, seed, family)
        rows.append(row)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        with tx_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "messages": messages}) + "\n")
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "seed",
                        "family",
                        "composite",
                        "calls",
                        "parse_failures",
                        "invalid_actions",
                        "seconds",
                    )
                }
            ),
            flush=True,
        )
    result = summary(rows)
    (a.out / f"{stem}.summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(main(), indent=1))
