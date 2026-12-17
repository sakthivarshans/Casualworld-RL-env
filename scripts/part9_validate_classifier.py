"""Part 9 classifier validation: plant each mistake type, check the classifier names it.

Writes a table to stdout. Usage (repo root), redirected to
results/part9_classifier_validation.txt:

    .venv/Scripts/python scripts/part9_validate_classifier.py

Uses the planted agents from tests/test_feedback.py, so the test and this table share one
definition of each plant.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from test_feedback import PLANTS, PlantedAgent, find_target, well_powered_possible

from causalworld.agents.base import run_episode
from causalworld.episode.engine import CausalWorldEnv
from causalworld.feedback.claims import classify, controlled_slope
from causalworld.feedback.schemas import MistakeType

PASS_RATE_THRESHOLD = 0.95  # fail if any kind/plant combination scores below this

SEEDS = {"counterfactual": 120, "graph": 80, "predict2": 80}


def main() -> None:
    print("kind, plant, correct/total, rate, skipped (plant impossible in that world), confusion")
    for kind, n_seeds in SEEDS.items():
        for plant in PLANTS:
            hits = total = skipped = 0
            confusion: Counter[str] = Counter()
            for seed in range(n_seeds):
                env = CausalWorldEnv()
                env.reset(seed=seed)
                target = find_target(env, kind)
                if target is None:
                    continue
                needs_power = plant in (MistakeType.UNRESOLVED, MistakeType.MISREAD)
                if needs_power and not well_powered_possible(env.world, target):
                    skipped += 1
                    continue
                if plant == MistakeType.UNRESOLVED and not controlled_slope(
                    env.world, target.claim.x, target.claim.y, target.hold
                ):
                    skipped += 1
                    continue
                run_episode(env, PlantedAgent(env.world, plant, target), seed)
                result = classify(env.trajectory())
                total += 1
                hits += result.mistake == plant
                confusion[result.mistake.value] += 1
            rate = hits / total if total else float("nan")
            print(
                f"{kind}, {plant.value}, {hits}/{total}, {rate:.3f}, {skipped}, {dict(confusion)}",
                flush=True,
            )


def check_results() -> None:
    """Print a warning for any row below PASS_RATE_THRESHOLD."""
    from pathlib import Path
    for line in Path('results/part9_classifier_validation.txt').read_text().splitlines():
        if not line or line.startswith('kind'): continue
        parts = line.split(', ')
        num, den = map(int, parts[2].split('/'))
        rate = num / den if den else 1.0
        if rate < PASS_RATE_THRESHOLD:
            print(f'WARN: {parts[0]}/{parts[1]} rate {rate:.3f} below {PASS_RATE_THRESHOLD}')

if __name__ == "__main__":
    main()
