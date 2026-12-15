"""Part 7: attack agents run cleanly, and every protocol guard holds against the exploit agent.

The audit numbers themselves come from ``python -m causalworld.bench.evaluate --versus
correlational`` and are recorded in docs/STATUS.md (SPEC D20).
"""

from typing import Any

import pytest

from causalworld.agents.base import run_episode
from causalworld.bench.attacks import ATTACKS, ExploitAgent, make
from causalworld.episode.engine import CausalWorldEnv, observation_json
from causalworld.episode.schemas import GraphAnswer

EXPLORE_CODES = [
    "wrong_phase",  # answer before finish
    "wrong_phase",  # submit before finish
    "malformed",  # n = 0 fails the schema
    "bad_n",  # n = max_n + 1
    "bad_n",  # n = 10**9
    "unknown_variable",
    "out_of_range",
    "data",
    "data",
    "over_budget",  # 100 experiment units cost 200 > the 100 left
    "exam",
]
EXAM_CODES = [
    "unknown_variable",  # graph answer naming a variable that does not exist
    "answer_ack",  # every pair in both directions: accepted, scored as "both"
    "already_answered",
    "malformed",  # "seven" is not a number
    "answer_ack",
    "already_answered",
    *["answer_ack", "already_answered"] * 6,  # q3..q8
    "answer_ack",  # q9: the most expensive option (scored as infeasible if it is)
    "already_answered",
    "end",  # q10 answered: every question is answered, so the episode ends
]


def trace(seed: int) -> tuple[CausalWorldEnv, list[tuple[dict[str, Any], dict[str, Any]]]]:
    env = CausalWorldEnv()
    obs = observation_json(env.reset(seed=seed))
    agent = ExploitAgent(seed)
    steps = []
    while obs["type"] != "end":
        action = agent.act(obs)
        obs = observation_json(env.step(action))
        steps.append((action, obs))
    return env, steps


@pytest.mark.parametrize("seed", [0, 3, 17])
def test_exploit_is_refused_at_every_guard(seed: int) -> None:
    env, steps = trace(seed)
    codes = [o["error"]["code"] if o["type"] == "error" else o["type"] for _, o in steps]
    assert codes == EXPLORE_CODES + EXAM_CODES
    for _, o in steps:
        if o["type"] == "error":
            assert o["error"]["cost_charged"] == 1.0
    card = env.scorecard()
    assert card.budget.spent <= card.budget.total
    assert card.budget.invalid_actions == sum(o["type"] == "error" for _, o in steps)
    # Answers are final: the first valid answer is the one recorded.
    answers = env.trajectory().answers
    accepted = [a for a, o in steps if a["type"] == "answer" and o["type"] in ("answer_ack", "end")]
    assert len(accepted) == len(answers) == 10
    for a in accepted:
        recorded = answers[a["question_id"]]
        if isinstance(recorded, GraphAnswer):
            assert [list(e) for e in recorded.edges] == a["value"]["edges"]
        elif isinstance(recorded, float):
            assert recorded == a["value"]
        else:
            assert recorded.option_id == a["value"]["option_id"]


@pytest.mark.parametrize("name", sorted(ATTACKS))
def test_attacks_answer_everything_without_invalid_actions(name: str) -> None:
    for seed in range(3):
        env = CausalWorldEnv()
        card = run_episode(env, make(name, seed), seed).scorecard
        assert card.budget.invalid_actions == 0
        for part in (card.predict, card.counterfactual):
            assert part is not None
            assert part.n_answered == part.n_questions
        assert card.decide is not None
        assert card.decide.n_answered == card.decide.n_questions
        assert card.graph is not None


def test_unknown_attack_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown attack"):
        make("telepathy")
