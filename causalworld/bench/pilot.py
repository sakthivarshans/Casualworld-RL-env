"""Part 10 pilot runner (SPEC section 12.2, decisions D14 and D26).

For each arm and run, the agent plays the run's training worlds in order. After each one it gets
that arm's feedback and rewrites its note. The final note is then frozen, and the agent plays the
fixed test worlds with feedback off. A note-free agent plays every test world ``baseline_reps``
times, giving S(empty, w). Every episode, feedback message and note is written to JSON lines, so
the analysis (``pilot_analysis.py``) reproduces from raw logs.

Paid runs are guarded. They need ``--approve-usd X``, and they stop starting new work once the
metered spend reaches X. ``--dry-run`` uses a scripted model and costs nothing.

    python -m causalworld.bench.pilot --dry-run --out results/pilot_dry
    python -m causalworld.bench.pilot --model claude-opus-5-5 --approve-usd 600 --out results/pilot
    python -m causalworld.bench.pilot --provider ollama --model qwen2.5:3b --out results/pilot_local

A local Ollama model (``--provider ollama``) costs nothing, so it needs no ``--approve-usd``.
"""

from __future__ import annotations

import argparse
import json
import secrets
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from causalworld.agents.base import run_episode
from causalworld.agents.llm import ChatModel, Completion, LLMAgent
from causalworld.bench.attacks import ATTACKS, ShortcutAgent
from causalworld.bench.cost import PRICES, Price
from causalworld.episode.engine import BatchRecord, CausalWorldEnv
from causalworld.episode.schemas import GraphAnswer
from causalworld.episode.scoring import composite_skill
from causalworld.feedback.arms import build_feedback, log_record, truncate_note
from causalworld.feedback.schemas import FeedbackArm

PILOT_ARMS = ("A", "B", "D", "E", "F")
TRAIN_FAMILIES = ("chain", "fork")
TEST_FAMILIES = ("collider", "mediator")


@dataclass(frozen=True)
class PilotConfig:
    arms: tuple[str, ...] = PILOT_ARMS
    runs: int = 3  # minimum 3 for variance components (SPEC §8)
    train_worlds: int = 10
    test_worlds: int = 50
    baseline_reps: int = 2
    workers: int = 8


def train_worlds(run: int, n: int) -> list[tuple[int, str]]:
    """Run ``run``'s training worlds, shared by every arm (D26): alternating chain and fork."""
    return [(100_000 * (run + 1) + k, TRAIN_FAMILIES[k % 2]) for k in range(n)]


def held_out_worlds(n: int) -> list[tuple[int, str]]:
    """The fixed test worlds, shared by every arm and run: alternating collider and mediator."""
    return [(k, TEST_FAMILIES[k % 2]) for k in range(n)]


# NEVER commit secrets/*.salt files; they are git-ignored by design
def load_salt(path: Path, create: bool) -> str:
    """The study's secret salt (D11), kept in git-ignored ``secrets/``."""
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    if not create:
        raise FileNotFoundError(f"{path} is missing; run once with --create-salt")
    path.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(32)
    path.write_text(salt, encoding="utf-8")
    return salt


def controlled_share(batches: Sequence[BatchRecord]) -> dict[str, float | None]:
    """SPEC 12.1: among experiment batches, the share that form a contrast with another batch
    setting the same targets and differing in exactly one value. Reported for target sets of
    size >= 1 and >= 2."""
    exps = [r.batch.do for r in batches if r.batch.kind == "experiment"]

    def paired(i: int) -> bool:
        a = exps[i]
        for j, b in enumerate(exps):
            if j != i and set(a) == set(b) and sum(a[k] != b[k] for k in a) == 1:
                return True
        return False

    out: dict[str, float | None] = {}
    for label, size in (("controlled_share", 1), ("controlled_share_multi", 2)):
        idx = [i for i, d in enumerate(exps) if len(d) >= size]
        out[label] = sum(paired(i) for i in idx) / len(idx) if idx else None
    return out


# Cost accounting: each episode's token usage is added after the episode ends
class Meter:
    """Thread-safe running cost of all model calls, with a hard ceiling."""

    def __init__(self, price: Price | None, ceiling: float | None) -> None:
        self.price, self.ceiling, self.usd = price, ceiling, 0.0
        self.lock = threading.Lock()

    def add(self, agent: LLMAgent) -> None:
        if self.price is None:
            return
        u = agent.usage
        cost = (
            u.input_tokens * self.price.input
            + u.output_tokens * self.price.output
            + u.cache_read_tokens * self.price.cache_read
            + u.cache_write_tokens * self.price.cache_write
        ) / 1e6
        with self.lock:
            self.usd += cost

    def exhausted(self) -> bool:
        return self.ceiling is not None and self.usd >= self.ceiling


class DryRunModel:
    """A free, scripted stand-in that exercises the whole pipeline (not a result)."""

    name = "dry-run"

    def __init__(self) -> None:
        self.queue: list[str] = []
        self.ranges: dict[str, list[float]] = {}
        self.explore = 0

    def complete(self, system: str, messages: list[dict[str, Any]]) -> Completion:
        last = messages[-1]["content"]
        try:
            head = json.loads(last.splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            head = {}
        kind = head.get("type")
        if kind == "reset":
            self.ranges = {v["name"]: v["range"] for v in head["variables"]}
            self.explore = 0
        if kind == "exam":
            self.queue = []
            for q in head["questions"]:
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
        phase = head.get("status", {}).get("phase") if kind != "end" else None
        if phase == "explore":
            self.explore += 1
            name = sorted(self.ranges)[self.explore % len(self.ranges)]
            lo, hi = self.ranges[name]
            action: dict[str, Any] = {"type": "finish"}
            if self.explore < 6:
                action = {"type": "experiment", "do": {name: lo if self.explore % 2 else hi}}
                action["n"] = 10
            text = json.dumps(action)
        elif phase == "exam":
            text = self.queue.pop(0) if self.queue else '{"type": "submit"}'
        else:  # the end observation plus feedback: write a note
            text = "Dry-run note: set one variable at two values and hold the others fixed."
        return Completion(text=text, content=text, stop_reason="dry_run")


ModelFactory = Callable[[], ChatModel]


@dataclass
class Logs:
    out: Path
    lock: threading.Lock = field(default_factory=threading.Lock)

    def write(self, name: str, row: dict[str, Any]) -> None:
        with self.lock, (self.out / name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")


def _episode_row(env: CausalWorldEnv, agent: LLMAgent, card: Any, **extra: Any) -> dict[str, Any]:
    traj = env.trajectory()
    graph = next((a for a in traj.answers.values() if isinstance(a, GraphAnswer)), None)
    return {
        **extra,
        "graph_edges": [list(e) for e in graph.edges] if graph else None,
        "episode_id": env.episode_id,
        "family": env.world.family,
        "graph": card.graph.skill if card.graph else None,
        "predict": card.predict.skill if card.predict else None,
        "counterfactual": card.counterfactual.skill if card.counterfactual else None,
        "decide": card.decide.skill if card.decide else None,
        "composite": composite_skill(card),
        "reward": card.reward,
        "budget_fraction": card.budget.fraction,
        "invalid_actions": card.budget.invalid_actions,
        **controlled_share(traj.batches),
        "usage": asdict(agent.usage),
        "scorecard": card.model_dump(mode="json"),
    }


def train_and_test(
    arm: str,
    run: int,
    cfg: PilotConfig,
    factory: ModelFactory,
    salt: str,
    logs: Logs,
    meter: Meter,
) -> str:
    note = ""
    run_id = f"pilot-{arm}-r{run + 1}"
    for seed, family in train_worlds(run, cfg.train_worlds):
        if meter.exhausted():
            return note
        env = CausalWorldEnv()
        agent = LLMAgent(factory(), note=note)
        card = run_episode(env, agent, seed, family=family, salt=salt + "/train").scorecard
        fb = build_feedback(FeedbackArm(arm), env.trajectory(), card, note, env.config.costs)
        raw = agent.write_note(fb.message.model_dump(mode="json"))
        new_note, cut = truncate_note(raw)
        meter.add(agent)
        logs.write("train.jsonl", _episode_row(env, agent, card, arm=arm, run=run, seed=seed))
        rec = log_record(run_id, FeedbackArm(arm), fb, note, new_note)
        logs.write("feedback.jsonl", {**rec.model_dump(mode="json"), "note_truncated": cut})
        note = new_note
    logs.write("notes.jsonl", {"arm": arm, "run": run, "run_id": run_id, "note": note})
    for seed, family in held_out_worlds(cfg.test_worlds):
        if meter.exhausted():
            break
        env = CausalWorldEnv()
        agent = LLMAgent(factory(), note=note)
        card = run_episode(env, agent, seed, family=family, salt=salt + "/test").scorecard
        meter.add(agent)
        logs.write("test.jsonl", _episode_row(env, agent, card, arm=arm, run=run, seed=seed))
    return note


def baseline(
    seed: int, family: str, rep: int, factory: ModelFactory, salt: str, logs: Logs, meter: Meter
) -> None:
    if meter.exhausted():
        return
    env = CausalWorldEnv()
    agent = LLMAgent(factory(), note="")
    card = run_episode(env, agent, seed, family=family, salt=salt + "/test").scorecard
    meter.add(agent)
    logs.write("baseline.jsonl", _episode_row(env, agent, card, rep=rep, seed=seed))


SHORTCUT_FLOORS = ("graph_sort_r2_desc", "graph_question", "graph_question_skeleton")


def floors(seed: int, family: str, salt: str, logs: Logs) -> None:
    """SPEC 12.1 shortcut diagnostics: what non-causal graph attacks score on each test world,
    and the descending-R^2 graph that agent answers are compared with. No model calls."""
    row: dict[str, Any] = {"seed": seed, "family": family}
    for name in SHORTCUT_FLOORS:
        env = CausalWorldEnv()
        card = run_episode(
            env, ShortcutAgent(ATTACKS[name]), seed, family=family, salt=salt + "/test"
        ).scorecard
        answer = next(a for a in env.trajectory().answers.values() if isinstance(a, GraphAnswer))
        row[name] = {
            "graph": card.graph.skill if card.graph else None,
            "edges": [list(e) for e in answer.edges],
        }
    logs.write("floors.jsonl", row)


def run_pilot(
    cfg: PilotConfig, factory: ModelFactory, salt: str, out: Path, meter: Meter
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    names = ("train", "test", "baseline", "feedback", "notes", "floors")
    for name in (f"{n}.jsonl" for n in names):
        (out / name).write_text("", encoding="utf-8")
    logs = Logs(out)
    for seed, fam in held_out_worlds(cfg.test_worlds):
        floors(seed, fam, salt, logs)
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        jobs: list[Future[Any]] = [
            pool.submit(train_and_test, arm, run, cfg, factory, salt, logs, meter)
            for arm in cfg.arms
            for run in range(cfg.runs)
        ]
        jobs += [
            pool.submit(baseline, seed, fam, rep, factory, salt, logs, meter)
            for seed, fam in held_out_worlds(cfg.test_worlds)
            for rep in range(cfg.baseline_reps)
        ]
        for j in jobs:
            j.result()
    summary = {
        "config": asdict(cfg),
        "usd_metered": meter.usd,
        "stopped_by_ceiling": meter.exhausted(),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--model", default=None)
    p.add_argument("--effort", default="medium")
    p.add_argument("--approve-usd", type=float, default=None)
    p.add_argument("--out", type=Path, default=Path("results/pilot"))
    p.add_argument("--salt-file", type=Path, default=Path("secrets/pilot.salt"))
    p.add_argument("--create-salt", action="store_true")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--train", type=int, default=10)
    p.add_argument("--test", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--provider", choices=("anthropic", "ollama"), default="anthropic")
    p.add_argument("--num-ctx", type=int, default=32_768)
    a = p.parse_args(argv)
    cfg = PilotConfig(runs=a.runs, train_worlds=a.train, test_worlds=a.test, workers=a.workers)
    if a.dry_run:
        return run_pilot(cfg, DryRunModel, "dry-run-salt", a.out, Meter(None, None))
    if a.provider == "ollama":
        from causalworld.agents.ollama_model import OllamaChatModel

        if a.model is None:
            raise SystemExit("--provider ollama needs --model (an Ollama model tag).")
        salt = load_salt(a.salt_file, a.create_salt)
        local = Meter(None, None)  # local inference: no money is spent
        return run_pilot(
            cfg, lambda: OllamaChatModel(a.model, num_ctx=a.num_ctx), salt, a.out, local
        )
    if a.model is None or a.approve_usd is None:
        raise SystemExit("A paid run needs --model and --approve-usd (see bench/cost.py).")
    from causalworld.agents.anthropic_model import AnthropicChatModel

    salt = load_salt(a.salt_file, a.create_salt)
    meter = Meter(PRICES.get(a.model), a.approve_usd)
    if meter.price is None:
        raise SystemExit(f"No price for {a.model}; add it to bench/cost.py first.")
    return run_pilot(cfg, lambda: AnthropicChatModel(a.model, effort=a.effort), salt, a.out, meter)


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(main(), indent=1))

# Seed bases: train worlds use 100_000*run + k, test worlds use 0..n-1
TRAIN_SEED_BASE: int = 100_000
