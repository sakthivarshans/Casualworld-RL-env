"""Episode scoring: skill formula, normalisation and composite score (SPEC §6.3).

Negative skill means worse than random. Skill is clipped to [-1, 1].
"""
"""Scoring (docs/SPEC.md section 7): per-type metrics, skill, points, reward and the scorecard."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from causalworld.episode.questions import GAP_GRAPH, Truth, f1_from_counts, graph_f1
from causalworld.episode.schemas import (
    SCHEMA_VERSION,
    BudgetUse,
    DecideAnswer,
    DecideScore,
    ErrorTypeScore,
    GraphAnswer,
    GraphScore,
    QuestionResult,
    QuestionType,
    Scorecard,
)

DEFAULT_WEIGHTS: dict[QuestionType, float] = {
    "graph": 1.0,
    "predict": 1.0,
    "counterfactual": 1.0,
    "decide": 1.0,
}

AnswerValue = float | GraphAnswer | DecideAnswer


def clip_skill(skill: float) -> float:
    return float(min(1.0, max(-1.0, skill)))


def points(skill: float) -> float:
    return (clip_skill(skill) + 1.0) / 2.0


def graph_claims(answer: GraphAnswer, truth: Truth) -> dict[tuple[str, str], str]:
    """Per-pair claims from a list of directed edges (both directions -> "both")."""
    claims: dict[tuple[str, str], set[str]] = {}
    for a, b in answer.edges:
        if (a, b) in truth.pairs:
            claims.setdefault((a, b), set()).add("forward")
        elif (b, a) in truth.pairs:
            claims.setdefault((b, a), set()).add("backward")
    return {p: ("both" if len(s) == 2 else next(iter(s))) for p, s in claims.items()}


@dataclass(frozen=True)
class ScoredQuestion:
    result: QuestionResult
    error: float
    """Capped error (numeric), capped regret (decide) or F1 (graph)."""
    reference: float


def score_question(truth: Truth, answer: AnswerValue | None) -> ScoredQuestion:
    qt = truth.question_type
    if qt == "graph":
        rf1 = truth.random_reference
        scored = (1.0 - rf1) >= GAP_GRAPH
        if isinstance(answer, GraphAnswer):
            tp, fp, fn, shd = graph_f1(truth.pairs, graph_claims(answer, truth))
            f1 = f1_from_counts(tp, fp, fn)
            skill = clip_skill((f1 - rf1) / (1.0 - rf1)) if scored else None
        else:
            shd = len([p for p, t in truth.pairs.items() if t != "none"])
            f1, skill = 0.0, (-1.0 if scored else None)
        res = QuestionResult(
            question_id=truth.question_id,
            question_type=qt,
            answered=isinstance(answer, GraphAnswer),
            scored=scored,
            error=float(shd),
            skill=skill,
        )
        return ScoredQuestion(res, f1, rf1)

    r = truth.random_reference
    if qt in ("predict", "counterfactual"):
        answered = isinstance(answer, float | int) and not isinstance(answer, bool)
        if answered:
            assert truth.value is not None
            e = min(abs(float(answer) - truth.value) / truth.scale, 2 * r)  # type: ignore[arg-type]
        else:
            e = 2 * r
    else:
        answered = isinstance(answer, DecideAnswer)
        u = truth.utilities
        best = max(u[k] for k in truth.feasible)
        if answered and answer.option_id in truth.feasible:  # type: ignore[union-attr]
            e = min(best - u[answer.option_id], 2 * r)  # type: ignore[union-attr]
        else:
            e = 2 * r
    res = QuestionResult(
        question_id=truth.question_id,
        question_type=qt,
        answered=answered,
        scored=True,
        error=float(e),
        skill=clip_skill(1.0 - e / r),
    )
    return ScoredQuestion(res, float(e), r)


def _numeric_score(items: Sequence[ScoredQuestion]) -> ErrorTypeScore | None:
    if not items:
        return None
    scored = [s for s in items if s.result.scored]
    if not scored:
        return ErrorTypeScore(
            n_questions=len(items),
            n_answered=sum(s.result.answered for s in items),
            n_scored=0,
            mean_error=None,
            random_error=None,
            oracle_error=None,
            skill=None,
            points=None,
        )
    e = float(np.mean([s.error for s in scored]))
    r = float(np.mean([s.reference for s in scored]))
    skill = clip_skill(1.0 - e / r)
    return ErrorTypeScore(
        n_questions=len(items),
        n_answered=sum(s.result.answered for s in items),
        n_scored=len(scored),
        mean_error=e,
        random_error=r,
        oracle_error=0.0,
        skill=skill,
        points=points(skill),
    )


def _decide_score(items: Sequence[ScoredQuestion]) -> DecideScore | None:
    if not items:
        return None
    e = float(np.mean([s.error for s in items]))
    r = float(np.mean([s.reference for s in items]))
    skill = clip_skill(1.0 - e / r)
    return DecideScore(
        n_questions=len(items),
        n_answered=sum(s.result.answered for s in items),
        n_scored=len(items),
        mean_regret=e,
        random_regret=r,
        skill=skill,
        points=points(skill),
    )


def graph_precision_recall(truth: Truth, answer: AnswerValue | None) -> tuple[float, float]:
    if not isinstance(answer, GraphAnswer):
        return 0.0, 0.0
    tp, fp, fn, _ = graph_f1(truth.pairs, graph_claims(answer, truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return precision, recall


def build_scorecard(
    episode_id: str,
    truths: Sequence[Truth],
    answers: Mapping[str, AnswerValue],
    budget: BudgetUse,
    weights: Mapping[QuestionType, float] = DEFAULT_WEIGHTS,
) -> Scorecard:
    scored = [score_question(t, answers.get(t.question_id)) for t in truths]
    by_type: dict[str, list[ScoredQuestion]] = {}
    truth_by_type: dict[str, list[Truth]] = {}
    for s, t in zip(scored, truths, strict=True):
        by_type.setdefault(t.question_type, []).append(s)
        truth_by_type.setdefault(t.question_type, []).append(t)

    graph = None
    if by_type.get("graph"):
        g, gt = by_type["graph"][0], truth_by_type["graph"][0]
        precision, recall = graph_precision_recall(gt, answers.get(gt.question_id))
        skill = g.result.skill
        graph = GraphScore(
            precision=precision,
            recall=recall,
            f1=g.error,
            shd=int(g.result.error or 0),
            random_f1=g.reference,
            random_shd=gt.random_shd,
            confounded_f1=None,
            skill=skill,
            points=points(skill) if skill is not None else None,
        )
    predict = _numeric_score(by_type.get("predict", []))
    counterfactual = _numeric_score(by_type.get("counterfactual", []))
    decide = _decide_score(by_type.get("decide", []))

    parts: list[tuple[QuestionType, float | None]] = [
        ("graph", graph.points if graph else None),
        ("predict", predict.points if predict else None),
        ("counterfactual", counterfactual.points if counterfactual else None),
        ("decide", decide.points if decide else None),
    ]
    num = sum(weights[k] * p for k, p in parts if p is not None)
    den = sum(weights[k] for k, p in parts if p is not None)
    reward = num / den if den else 0.0
    return Scorecard(
        schema_version=SCHEMA_VERSION,
        episode_id=episode_id,
        graph=graph,
        predict=predict,
        counterfactual=counterfactual,
        decide=decide,
        budget=budget,
        reward=float(reward),
        reward_weights=dict(weights),
        questions=[s.result for s in scored],
    )


def composite_skill(card: Scorecard) -> float:
    """Mean clipped skill over the question types present (SPEC section 12.1, S)."""
    skills = [
        part.skill
        for part in (card.graph, card.predict, card.counterfactual, card.decide)
        if part is not None and part.skill is not None
    ]
    return float(np.mean(skills)) if skills else 0.0

# Negative skill means worse than random; clipped at -1 (error = 2 * random_error)
