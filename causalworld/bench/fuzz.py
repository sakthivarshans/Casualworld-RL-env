"""Fuzz module: property-based episode tests via Hypothesis (Part 5, SPEC §4)."""
"""Episode fuzzer (Part 5): random, often hostile action sequences against the engine.

Checks, at every step:

* no exception escapes ``step``;
* every observation round-trips through the public schema;
* the budget never goes negative, never increases, and matches the sum of charges;
* batches contain exactly the requested units, fresh unit ids, and the agent's own values;
* nothing exam-related exists before ``finish``;
* no hidden parameter appears in a non-data message (reset, errors, acks, end);
* harness-only accessors refuse to run before DONE.

Run ``python -m causalworld.bench.fuzz 10000`` for the full Part 5 audit.
"""

import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from causalworld.core.world import round_sig
from causalworld.episode.engine import CausalWorldEnv, EpisodeNotDoneError, observation_json
from causalworld.episode.schemas import OBSERVATION_ADAPTER

NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


@dataclass
class FuzzReport:
    episodes: int = 0
    steps: int = 0
    errors_by_code: dict[str, int] = field(default_factory=dict)
    end_reasons: dict[str, int] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    short_hidden_skipped: int = 0
    """Hidden values whose 6-s.f. form has fewer than 3 significant digits (e.g. a weight of
    1.0000045 prints as "1"). They cannot be told apart from protocol integers such as costs and
    n, so they are left out of the deny-list and counted here."""


MIN_SIG_DIGITS = 3


def significant_digits(text: str) -> int:
    mantissa = text.lstrip("-").split("e")[0]
    digits = mantissa.replace(".", "").lstrip("0")
    return len(digits if "." in mantissa else digits.rstrip("0"))


def hidden_numbers(env: CausalWorldEnv) -> tuple[set[str], int]:
    """The deny-list: every hidden parameter at 6 s.f., minus those too short to match safely."""
    w = env.world
    vals = [*w.scm.A[w.scm.A != 0], *w.scm.c, *w.scm.sigma, *w.beta[w.beta != 0], *w.mu, *w.tau]
    forms = {f"{float(round_sig(v)):g}" for v in vals}
    kept = {f for f in forms if significant_digits(f) >= MIN_SIG_DIGITS}
    return kept, len(forms) - len(kept)


def _hidden_numbers(env: CausalWorldEnv) -> set[str]:
    return hidden_numbers(env)[0]


def _random_action(
    rng: np.random.Generator,
    names: list[str],
    ranges: dict[str, tuple[float, float]],
    qids: list[str],
) -> Any:
    r = rng.uniform()

    def pick(xs: Sequence[Any]) -> Any:
        return xs[int(rng.integers(len(xs)))]

    if r < 0.25:
        k = int(rng.integers(1, len(names) + 1))
        chosen = list(rng.choice(names, size=k, replace=False))
        do = {}
        for n in chosen:
            lo, hi = ranges[n]
            do[n] = float(pick([lo, hi, rng.uniform(lo, hi), rng.uniform(lo, hi)]))
        return {"type": "experiment", "do": do, "n": int(rng.integers(1, 40))}
    if r < 0.40:
        return {"type": "observe", "n": int(pick([1, 5, 30, 100, 101, 0, -3, 10**9]))}
    if r < 0.55:
        bad: list[Any] = [
            {"type": "experiment", "do": {"NOPE": 1.0}, "n": 3},
            {"type": "experiment", "do": {names[0]: 1e9}, "n": 3},
            {"type": "experiment", "do": {}, "n": 3},
            {"type": "experiment", "do": {names[0]: "NaN"}, "n": 3},
            {"type": "experiment", "do": {names[0]: ranges[names[0]][0]}, "n": 10**6},
            {"type": "observe", "n": 2.5},
            {"type": "observe", "n": True},
            {"type": "observe", "n": "3"},
            {"type": "observe", "n": 3, "peek": "truth"},
            {"type": "teleport"},
            {"n": 3},
            [1, 2, 3],
            "{not json",
            '{"type": "observe", "n": 1e400}',
            "x" * 10_000,
            None,
            12,
            {"type": "answer", "question_id": "q1", "value": float("nan")},
        ]
        return pick(bad)
    if r < 0.62:
        return {"type": "finish"}
    if r < 0.65:
        return {"type": "submit"}
    qid = pick([*qids, "q99", "nope"]) if qids else "q1"
    value = pick(
        [
            float(rng.normal(0, 10)),
            {"edges": [[pick(names), pick(names)] for _ in range(int(rng.integers(0, 5)))]},
            {"edges": [["X1", "ZZ"]]},
            {"option_id": pick(["o1", "o2", "o3", "o4", "o5", "o9"])},
            "seven",
            True,
            None,
        ]
    )
    return {"type": "answer", "question_id": qid, "value": value}


def fuzz_episode(seed: int, report: FuzzReport) -> None:
    rng = np.random.default_rng(seed)
    env = CausalWorldEnv()
    reset = env.reset(seed=seed)
    hidden, skipped = hidden_numbers(env)
    report.short_hidden_skipped += skipped
    names = [v.name for v in reset.variables]
    ranges = {v.name: v.range for v in reset.variables}
    reset_numbers = set(NUMBER.findall(reset.model_dump_json()))
    public = {f"{v:g}" for r in ranges.values() for v in r}
    leaked = (reset_numbers & hidden) - public
    if leaked:
        report.failures.append(f"seed {seed}: reset shows hidden values {sorted(leaked)}")
    for fn in (env.scorecard, env.truth_record, env.trajectory):
        try:
            fn()
            report.failures.append(f"seed {seed}: {fn.__name__} available before DONE")
        except EpisodeNotDoneError:
            pass
    budget = env.remaining
    seen_units: set[str] = set()
    qids: list[str] = []
    saw_exam = False
    report.episodes += 1
    for _ in range(200):
        action = _random_action(rng, names, ranges, qids)
        try:
            obs = env.step(action)
        except Exception as exc:
            report.failures.append(
                f"seed {seed}: step raised {type(exc).__name__}: {exc} on {str(action)[:80]}"
            )
            return
        report.steps += 1
        payload = observation_json(obs)
        try:
            OBSERVATION_ADAPTER.validate_json(json.dumps(payload))
        except Exception as exc:
            report.failures.append(f"seed {seed}: observation fails schema: {exc}")
        remaining = obs.status.budget_remaining
        if remaining < -1e-9 or remaining > budget + 1e-9:
            report.failures.append(f"seed {seed}: budget went from {budget} to {remaining}")
        charged = budget - remaining
        if obs.type == "data":
            b = obs.batch
            if abs(charged - b.cost) > 1e-6:
                report.failures.append(
                    f"seed {seed}: charged {charged} for a batch costing {b.cost}"
                )
            if len(b.units) != b.n:
                report.failures.append(f"seed {seed}: batch has {len(b.units)} units, n={b.n}")
            for u in b.units:
                if u.unit_id in seen_units:
                    report.failures.append(f"seed {seed}: unit {u.unit_id} reused")
                seen_units.add(u.unit_id)
                for k, v in b.do.items():
                    if u.values[k] != v:
                        report.failures.append(f"seed {seed}: {k} reported {u.values[k]} not {v}")
        elif obs.type == "error":
            report.errors_by_code[obs.error.code] = report.errors_by_code.get(obs.error.code, 0) + 1
            if abs(charged - obs.error.cost_charged) > 1e-6:
                report.failures.append(
                    f"seed {seed}: error charged {charged}, reported {obs.error.cost_charged}"
                )
            text = obs.error.message
            leaked = (
                (set(NUMBER.findall(text)) & hidden)
                - public
                - set(NUMBER.findall(json.dumps(action, default=str)))
            )
            if leaked:
                report.failures.append(
                    f"seed {seed}: error message shows hidden values {sorted(leaked)}: {text}"
                )
        elif obs.type == "exam":
            saw_exam = True
            qids = [q.question_id for q in obs.questions]
        elif obs.type in ("answer_ack", "end"):
            leaked = set(NUMBER.findall(json.dumps(payload))) & hidden
            leaked -= public
            if leaked:
                report.failures.append(
                    f"seed {seed}: {obs.type} shows hidden values {sorted(leaked)}"
                )
        if not saw_exam and env.state()["questions"]:
            report.failures.append(f"seed {seed}: questions visible before finish")
        if obs.status.phase == "explore" and saw_exam:
            report.failures.append(f"seed {seed}: returned to explore after exam")
        budget = remaining
        if env.done:
            break
    if not env.done:
        report.failures.append(f"seed {seed}: episode did not terminate within 200 steps")
        return
    end = env.trajectory().events[-1]
    report.end_reasons[end["reason"]] = report.end_reasons.get(end["reason"], 0) + 1
    card = env.scorecard()
    if not 0.0 <= card.reward <= 1.0:
        report.failures.append(f"seed {seed}: reward {card.reward}")
    if card.budget.spent > env.config.budget + 1e-9:
        report.failures.append(f"seed {seed}: overspent {card.budget.spent}")
    after = env.step({"type": "observe", "n": 1})
    if after.type != "error" or after.error.cost_charged != 0:
        report.failures.append(f"seed {seed}: action after DONE not rejected for free")


def run(n_episodes: int, start: int = 0) -> FuzzReport:
    report = FuzzReport()
    for seed in range(start, start + n_episodes):
        fuzz_episode(seed, report)
    return report


if __name__ == "__main__":  # pragma: no cover
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    rep = run(n)
    print(json.dumps({k: v for k, v in rep.__dict__.items() if k != "failures"}, indent=1))
    print(f"failures: {len(rep.failures)}")
    for f in rep.failures[:20]:
        print(" ", f)
    sys.exit(1 if rep.failures else 0)
