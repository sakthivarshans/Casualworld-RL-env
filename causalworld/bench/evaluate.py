"""Evaluate agents on many worlds and report paired bootstrap confidence intervals and compare them with paired bootstrap intervals (Part 6, 7).

Per-world results are written as JSON lines, so every reported number can be recomputed from
raw logs (brief Part 13).

    python -m causalworld.bench.evaluate --seeds 1000 --out results/part6_baselines.jsonl

Pairs are formed along ``--agents`` (each agent minus the next), or, with ``--versus NAME``,
every agent minus NAME (the Part 7 audit). The summary also breaks every mean down by family.
"""

import argparse
import itertools
import json
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from causalworld.agents.base import Agent, run_episode
from causalworld.agents.baselines import (
    CorrelationalAgent,
    ExperimentalAgent,
    OracleAgent,
    RandomAgent,
)
from causalworld.bench.attacks import make as make_attack
from causalworld.core.world import World
from causalworld.episode.engine import CausalWorldEnv
from causalworld.episode.scoring import composite_skill

METRICS = ("graph", "predict", "counterfactual", "decide", "composite", "reward")


def make_agent(name: str, seed: int, world: World) -> Agent:
    if name == "random":
        return RandomAgent(seed)
    if name == "correlational":
        return CorrelationalAgent()
    if name == "experimental":
        return ExperimentalAgent(seed=seed)
    if name == "oracle":
        return OracleAgent(world)
    return make_attack(name, seed)


def evaluate_world(args: tuple[int, Sequence[str], str | None]) -> list[dict[str, Any]]:
    seed, agents, family = args
    out = []
    for name in agents:
        env = CausalWorldEnv()
        env.reset(seed=seed, family=family)
        world = env.world
        agent = make_agent(name, seed, world)
        card = run_episode(env, agent, seed, family=family).scorecard
        out.append(
            {
                "seed": seed,
                "agent": name,
                "family": world.family,
                "d": world.d,
                "graph": card.graph.skill if card.graph else None,
                "predict": card.predict.skill if card.predict else None,
                "counterfactual": card.counterfactual.skill if card.counterfactual else None,
                "decide": card.decide.skill if card.decide else None,
                "composite": composite_skill(card),
                "reward": card.reward,
                "budget_fraction": card.budget.fraction,
                "invalid_actions": card.budget.invalid_actions,
            }
        )
    return out


def run(
    seeds: Sequence[int],
    agents: Sequence[str],
    family: str | None = None,
    workers: int | None = None,
) -> list[dict[str, Any]]:
    jobs = [(s, list(agents), family) for s in seeds]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    rows: list[dict[str, Any]] = []
    if workers == 1:
        for j in jobs:
            rows.extend(evaluate_world(j))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk in pool.map(evaluate_world, jobs, chunksize=8):
                rows.extend(chunk)
    return rows


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, reps: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of a - b over worlds, with a 95% percentile bootstrap interval (worlds resampled)."""
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(reps, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def table(rows: Sequence[dict[str, Any]], metric: str) -> dict[str, np.ndarray]:
    by: dict[str, dict[int, float]] = {}
    for r in rows:
        if r[metric] is not None:
            by.setdefault(r["agent"], {})[r["seed"]] = float(r[metric])
    common = sorted(set.intersection(*(set(v) for v in by.values())))
    return {k: np.array([v[s] for s in common]) for k, v in by.items()}


def summarise(
    rows: Sequence[dict[str, Any]],
    order: Sequence[str],
    metrics: Sequence[str] = METRICS,
    versus: str | None = None,
    by_family: bool = True,
) -> dict[str, Any]:
    """Means and paired differences: along ``order``, or every agent minus ``versus``."""
    out: dict[str, Any] = {"n_worlds": len({r["seed"] for r in rows}), "means": {}, "pairs": {}}
    if versus is None:
        pairs = list(itertools.pairwise(order))
    else:
        pairs = [(a, versus) for a in order if a != versus]
    for m in metrics:
        t = table(rows, m)
        out["means"][m] = {k: float(v.mean()) for k, v in t.items()}
        for hi, lo in pairs:
            if hi in t and lo in t:
                mean, l95, h95 = paired_bootstrap(t[hi], t[lo])
                out["pairs"][f"{m}: {hi} - {lo}"] = {"mean": mean, "ci95": [l95, h95]}
    if by_family:
        families = sorted({r["family"] for r in rows})
        if len(families) > 1:
            out["by_family"] = {
                f: summarise(
                    [r for r in rows if r["family"] == f], order, metrics, versus, by_family=False
                )
                for f in families
            }
    return out


def write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main(
    argv: Sequence[str] | None = None,
    *,
    default_agents: Sequence[str] = ("oracle", "experimental", "correlational", "random"),
) -> dict[str, Any]:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=1000)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--agents", nargs="*", default=list(default_agents))
    p.add_argument("--family", default=None)
    p.add_argument("--out", type=Path, default=Path("results/part6_baselines.jsonl"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--versus", default=None, help="pair every agent against this one")
    a = p.parse_args(argv)
    rows = run(range(a.start, a.start + a.seeds), a.agents, a.family, a.workers)
    write_jsonl(rows, a.out)
    summary = summarise(rows, a.agents, versus=a.versus)
    a.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":  # pragma: no cover
    main()

# Bootstrap resampling count for confidence intervals (SPEC §8)
N_BOOTSTRAP: int = 2_000
