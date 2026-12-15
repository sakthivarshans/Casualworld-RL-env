"""Part 5: episode engine and question generator (SPEC sections 5 and 6)."""

import numpy as np
import pytest

from causalworld.bench.fuzz import FuzzReport, fuzz_episode
from causalworld.core.world import generate_world
from causalworld.episode.engine import CausalWorldEnv, EpisodeNotDoneError
from causalworld.episode.questions import generate_exam
from causalworld.episode.schemas import ErrorCode, ErrorObservation, ExamPlan, GraphQuestion


def fresh(seed: int = 1) -> tuple[CausalWorldEnv, list[str]]:
    env = CausalWorldEnv()
    r = env.reset(seed=seed)
    return env, [v.name for v in r.variables]


def test_reset_shows_only_public_facts() -> None:
    env, names = fresh()
    r = env.reset(seed=1)
    assert names == [f"X{k + 1}" for k in range(len(names))]
    assert set(r.model_dump()) == {
        "type",
        "schema_version",
        "episode_id",
        "level",
        "skin",
        "variables",
        "costs",
        "limits",
        "exam_plan",
        "goal",
        "status",
    }
    # the id is an opaque hash of the world key, so it changes with the (secret) salt
    other = CausalWorldEnv().reset(seed=1, salt="secret")
    assert r.episode_id != other.episode_id
    assert len(r.episode_id) == 15


def test_observe_and_experiment_charge_correctly() -> None:
    env, names = fresh()
    obs = env.step({"type": "observe", "n": 10})
    assert obs.type == "data"
    assert obs.status.budget_remaining == 290
    w = env.world
    hi0, lo1 = float(w.hi[w.index(names[0])]), float(w.lo[w.index(names[1])])
    exp = env.step({"type": "experiment", "do": {names[0]: hi0, names[1]: lo1}, "n": 5})
    assert exp.type == "data"
    assert exp.batch.cost == 10
    assert exp.status.budget_remaining == 280
    assert all(u.values[names[0]] == hi0 for u in exp.batch.units)


def test_units_are_fresh_and_reproducible() -> None:
    env1, _ = fresh(5)
    env2, _ = fresh(5)
    a = env1.step({"type": "observe", "n": 3})
    b = env2.step({"type": "observe", "n": 3})
    assert a.type == b.type == "data"
    assert a.batch.units == b.batch.units
    c = env1.step({"type": "observe", "n": 3})
    assert c.type == "data"
    assert {u.unit_id for u in a.batch.units}.isdisjoint({u.unit_id for u in c.batch.units})


@pytest.mark.parametrize(
    ("action", "code"),
    [
        ('{"type": "observe", "n": 0}', ErrorCode.MALFORMED),
        ({"type": "observe", "n": 101}, ErrorCode.BAD_N),
        ({"type": "experiment", "do": {"ZZ": 1.0}, "n": 1}, ErrorCode.UNKNOWN_VARIABLE),
        ({"type": "experiment", "do": {"X1": 1e9}, "n": 1}, ErrorCode.OUT_OF_RANGE),
        ({"type": "answer", "question_id": "q1", "value": 1.0}, ErrorCode.WRONG_PHASE),
        ({"type": "submit"}, ErrorCode.WRONG_PHASE),
        ("garbage", ErrorCode.MALFORMED),
    ],
)
def test_invalid_actions_cost_and_explain(action: object, code: ErrorCode) -> None:
    env, _ = fresh()
    obs = env.step(action)  # type: ignore[arg-type]
    assert obs.type == "error"
    assert obs.error.code == code
    assert obs.error.cost_charged == 1.0
    assert obs.status.budget_remaining == 299
    assert obs.error.message


def test_over_budget_is_rejected_without_data() -> None:
    env, _names = fresh()
    for _ in range(3):
        env.step({"type": "observe", "n": 100})
    obs = env.step({"type": "observe", "n": 1})
    assert obs.type == "error"
    assert obs.error.code == ErrorCode.OVER_BUDGET
    assert obs.error.cost_charged == 0.0  # nothing left to charge
    assert env.budget_use().spent == 300


def test_explore_step_limit_forces_exam() -> None:
    env, _ = fresh()
    for _ in range(40):
        env.step({"type": "observe", "n": 1})
    obs = env.step({"type": "observe", "n": 1})
    assert obs.type == "exam"
    assert obs.reason == "step_limit"
    assert env.budget_use().observe_units == 40


def run_to_exam(env: CausalWorldEnv) -> list[object]:
    exam = env.step({"type": "finish"})
    assert exam.type == "exam"
    return list(exam.questions)


def test_exam_does_not_depend_on_trajectory() -> None:
    env1, names = fresh(9)
    env2, _ = fresh(9)
    env1.step({"type": "observe", "n": 50})
    env1.step(
        {
            "type": "experiment",
            "do": {names[0]: float(env1.world.lo[env1.world.index(names[0])])},
            "n": 10,
        }
    )
    assert run_to_exam(env1) == run_to_exam(env2)


def test_answers_are_final_and_typed() -> None:
    env, _ = fresh()
    questions = run_to_exam(env)
    graph_q = questions[0]
    assert isinstance(graph_q, GraphQuestion)
    bad = env.step({"type": "answer", "question_id": graph_q.question_id, "value": 3.0})
    assert bad.type == "error"
    assert bad.error.code == ErrorCode.WRONG_ANSWER_TYPE
    ok = env.step({"type": "answer", "question_id": graph_q.question_id, "value": {"edges": []}})
    assert ok.type == "answer_ack"
    again = env.step({"type": "answer", "question_id": graph_q.question_id, "value": {"edges": []}})
    assert again.type == "error"
    assert again.error.code == ErrorCode.ALREADY_ANSWERED
    loop = env.step(
        {"type": "answer", "question_id": graph_q.question_id, "value": {"edges": [["X1", "X1"]]}}
    )
    assert loop.type == "error"


def test_harness_accessors_wait_for_done() -> None:
    env, _ = fresh()
    run_to_exam(env)
    with pytest.raises(EpisodeNotDoneError):
        env.scorecard()
    end = env.step({"type": "submit"})
    assert end.type == "end"
    assert end.reason == "submitted"
    card = env.scorecard()
    assert card.reward == 0.0  # nothing answered: every type at 0 points (D4)
    assert all(q.answered is False for q in card.questions)
    after = env.step({"type": "observe", "n": 1})
    assert after.type == "error"
    assert after.error.cost_charged == 0.0


def test_state_is_public() -> None:
    env, _ = fresh()
    env.step({"type": "observe", "n": 2})
    s = env.state()
    assert set(s) == {"episode_id", "status", "batches", "questions", "answered"}
    assert s["questions"] == []


@pytest.mark.parametrize("seed", range(300))
def test_exam_generation_is_valid(seed: int) -> None:
    w = generate_world(seed)
    exam = generate_exam(w, ExamPlan(graph=1, predict=4, counterfactual=3, decide=2))
    assert [q.question_id for q, _ in exam] == [f"q{k}" for k in range(1, 11)]
    for q, t in exam:
        assert t.random_reference > 0
        if q.type == "predict":
            assert q.target not in q.do
            idx = {w.index(k): v for k, v in q.do.items()}
            assert t.value == pytest.approx(w.scm.mean(idx)[w.index(q.target)])
        if q.type == "counterfactual":
            x = np.array([[q.unit.values[n] for n in w.names]])
            idx = {w.index(k): v for k, v in q.do.items()}
            assert t.value == pytest.approx(w.scm.counterfactual(x, idx)[0, w.index(q.target)])
        if q.type == "decide":
            feasible = [o for o in q.options if o.cost <= q.cost_limit]
            assert len(feasible) == 3
            assert q.target not in {k for o in q.options for k in o.do}
            assert max(t.utilities.values()) > max(t.utilities[o.option_id] for o in feasible)


def test_fuzz_finds_nothing() -> None:
    report = FuzzReport()
    for seed in range(150):
        fuzz_episode(seed, report)
    assert report.failures == []
    assert report.steps > 3000


def test_malformed_answer_names_each_accepted_form() -> None:
    """A union answer value fails once per form; the message must show more than 'number'."""
    env = CausalWorldEnv()
    env.reset(seed=1)
    env.step({"type": "finish"})
    bad = {"edges": [["X1", "X2"]], "option_id": "o1"}
    obs = env.step({"type": "answer", "question_id": "q1", "value": bad})
    assert isinstance(obs, ErrorObservation)
    assert obs.error.code == ErrorCode.MALFORMED
    assert "Extra inputs are not permitted" in obs.error.message

def test_env_fixture_starts_in_explore_phase(env) -> None:  # noqa: ANN001
    obs = env.step({"type": "observe", "n": 1})
    assert obs.status.phase == "explore"

def test_world_repr_is_readable() -> None:
    from causalworld.core.world import generate_world
    from causalworld.core.seeding import make_rng, Stream
    rng = make_rng("test", 0, Stream.WORLD)
    w = generate_world(rng, 3)
    assert "World(" in repr(w)
