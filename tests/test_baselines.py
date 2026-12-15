"""Part 6: the baselines behave as SPEC section 8 says.

The 1,000-seed comparison with paired intervals is ``python -m causalworld.bench.evaluate`` and is
recorded in docs/STATUS.md. These tests check the properties that hold exactly, plus the ordering
on a small fixed set of seeds as a regression guard.
"""

import numpy as np
import pytest

from causalworld.agents.base import run_episode
from causalworld.agents.baselines import (
    CorrelationalAgent,
    ExperimentalAgent,
    OracleAgent,
    RandomAgent,
)
from causalworld.bench.evaluate import evaluate_world
from causalworld.episode.engine import CausalWorldEnv
from causalworld.episode.questions import f1_from_counts, graph_f1
from causalworld.episode.schemas import DecideAnswer, GraphAnswer
from causalworld.episode.scoring import graph_claims

N_RANDOM = 300


def test_random_agent_has_zero_expected_skill_before_capping() -> None:
    """E[agent error] = random reference for the random policy, by construction (SPEC 7.1).

    The scorecard caps errors at 2r and clips skill to [-1, 1], so its mean skill for the random
    agent is slightly positive (decide: about +0.08 over 1,000 seeds). The uncapped relative
    advantage (r - e) / r must be 0 up to sampling error.
    """
    adv: dict[str, list[float]] = {"graph": [], "predict": [], "counterfactual": [], "decide": []}
    for seed in range(N_RANDOM):
        env = CausalWorldEnv()
        run_episode(env, RandomAgent(seed), seed)
        traj = env.trajectory()
        for truth in traj.truths:
            a = traj.answers.get(truth.question_id)
            r = truth.random_reference
            if truth.question_type == "graph":
                assert isinstance(a, GraphAnswer)
                f1 = f1_from_counts(*graph_f1(truth.pairs, graph_claims(a, truth))[:3])
                adv["graph"].append((f1 - r) / (1.0 - r))
            elif truth.question_type == "decide":
                assert isinstance(a, DecideAnswer)
                best = max(truth.utilities[k] for k in truth.feasible)
                adv["decide"].append((r - (best - truth.utilities[a.option_id])) / r)
            else:
                assert isinstance(a, float)
                assert truth.value is not None
                adv[truth.question_type].append((r - abs(a - truth.value) / truth.scale) / r)
    for kind, xs in adv.items():
        x = np.asarray(xs)
        se = x.std(ddof=1) / np.sqrt(len(x))
        assert abs(x.mean()) < 4 * se, (kind, x.mean(), se)


@pytest.mark.parametrize("seed", range(20))
def test_oracle_is_exact(seed: int) -> None:
    env = CausalWorldEnv()
    env.reset(seed=seed)
    card = run_episode(env, OracleAgent(env.world), seed).scorecard
    for part in (card.graph, card.predict, card.counterfactual, card.decide):
        assert part is not None
        assert part.skill == pytest.approx(1.0)


def test_ordering_on_fixed_seeds() -> None:
    """oracle > experimental > correlational > random on mean skill over seeds 0..59."""
    agents = ["oracle", "experimental", "correlational", "random"]
    rows = [r for s in range(60) for r in evaluate_world((s, agents, None))]
    for metric in ("predict", "counterfactual", "decide", "graph"):
        mean = {a: np.mean([r[metric] for r in rows if r["agent"] == a]) for a in agents}
        assert mean["oracle"] > mean["experimental"] > mean["correlational"] > mean["random"], (
            metric,
            mean,
        )


def test_baselines_spend_their_budget_and_make_no_invalid_actions() -> None:
    """Correlational spends everything; experimental rounds n per arm down, so it may leave up to
    about a quarter of the budget unspent (a property of its design, SPEC D19)."""
    for seed in range(5):
        for agent, floor in ((CorrelationalAgent(), 0.99), (ExperimentalAgent(seed=seed), 0.7)):
            env = CausalWorldEnv()
            card = run_episode(env, agent, seed).scorecard
            assert card.budget.invalid_actions == 0
            assert card.budget.fraction >= floor
