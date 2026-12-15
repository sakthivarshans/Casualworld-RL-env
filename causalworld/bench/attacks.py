"""Part 7 attack audit: try to score well without causal reasoning (SPEC sections 8 and 10).

Every attack is an ordinary agent on the public interface. It explores like the correlational
baseline (it observes until the budget is spent), so attacks and baseline see the same kind of
data. Each one then answers every question type with a fixed non-causal policy:

graph
    ``empty``; ``complete`` (all pairs, oriented by name); ``sort_variance``, ``sort_r2``,
    ``sort_name`` and the ``_desc`` reversals (sortnregress, Reisach et al. 2021: order the
    variables, regress each on its predecessors, keep |t| > 3); ``question`` (read edges off the
    exam itself: each predict or counterfactual question ``do(X) -> Y`` is claimed as ``X -> Y``,
    because targets are descendants of the intervened variable 75% of the time, SPEC section
    6.2); ``question_skeleton`` (the sortnregress skeleton under name order, each edge oriented
    by the exam's hints where they say anything).
predict
    ``midpoint`` (range midpoint); ``obs_mean`` (sample mean of Y); ``conditioning``
    (E[Y | X = x] by regression: confuses seeing with doing).
counterfactual
    ``midpoint``; ``obs_mean``; ``no_change`` (the factual Y); ``conditioning`` (factual Y plus the
    marginal regression slope times the change in X).
decide
    ``first``, ``cheapest``, ``max_cost``, ``most_vars`` (fixed rules on the option list) and
    ``corr_sign`` (score options by marginal regression slopes).

``ATTACKS`` names each attack by the policy it varies; the other types get the plain default
(empty graph, midpoint, first feasible option), so a single attack's effect is visible. ``best``
combines, per type, the policies that looked strongest in a 40-seed trial (it is a summary: the
pass rule, SPEC D20, is judged per metric over every attack); ``exploit`` abuses the protocol
(early answers, overspending, invalid values, answering twice, infeasible options).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from causalworld.agents.base import Agent, Json
from causalworld.agents.baselines import ExamPhaseMixin


@dataclass(frozen=True)
class Policy:
    graph: str = "empty"
    predict: str = "midpoint"
    counterfactual: str = "midpoint"
    decide: str = "first"


ATTACKS: dict[str, Policy] = {
    "graph_complete": Policy(graph="complete"),
    "graph_sort_variance": Policy(graph="sort_variance"),
    "graph_sort_variance_desc": Policy(graph="sort_variance_desc"),
    "graph_sort_r2": Policy(graph="sort_r2"),
    "graph_sort_r2_desc": Policy(graph="sort_r2_desc"),
    "graph_sort_name": Policy(graph="sort_name"),
    "graph_question": Policy(graph="question"),
    "graph_question_skeleton": Policy(graph="question_skeleton"),
    "predict_midpoint": Policy(),
    "predict_obs_mean": Policy(predict="obs_mean"),
    "predict_conditioning": Policy(predict="conditioning"),
    "cf_obs_mean": Policy(counterfactual="obs_mean"),
    "cf_no_change": Policy(counterfactual="no_change"),
    "cf_conditioning": Policy(counterfactual="conditioning"),
    "decide_cheapest": Policy(decide="cheapest"),
    "decide_max_cost": Policy(decide="max_cost"),
    "decide_most_vars": Policy(decide="most_vars"),
    "decide_corr_sign": Policy(decide="corr_sign"),
    "best": Policy(
        graph="question", predict="conditioning", counterfactual="conditioning", decide="corr_sign"
    ),
}

T_THRESHOLD = 3.0


def _ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and standard errors of y on [1, x]."""
    design = np.column_stack([np.ones(len(y)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    dof = max(1, len(y) - design.shape[1])
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.pinv(design.T @ design)
    return coef, np.sqrt(np.maximum(np.diag(cov), 0.0))


class ShortcutAgent(ExamPhaseMixin):
    """Observe the whole budget, then answer by a fixed non-causal ``Policy``."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    # exploration ------------------------------------------------------------------------------

    def act(self, observation: Json) -> Json:
        t = observation["type"]
        if t == "reset":
            self.names: list[str] = [v["name"] for v in observation["variables"]]
            self.ranges: dict[str, tuple[float, float]] = {
                v["name"]: (float(v["range"][0]), float(v["range"][1]))
                for v in observation["variables"]
            }
            self.max_n = observation["limits"]["max_n"]
            self.cost = observation["costs"]["observe_per_unit"]
            self.rows: list[list[float]] = []
            self.pending = []
        if t == "data":
            self.rows.extend(
                [u["values"][n] for n in self.names] for u in observation["batch"]["units"]
            )
        if t == "exam":
            self.start_exam(observation)
            self.questions = list(observation["questions"])
            self.data = np.asarray(self.rows, dtype=float).reshape(-1, len(self.names))
        if observation["status"]["phase"] == "exam":
            return self.next_answer()
        affordable = int(observation["status"]["budget_remaining"] // self.cost)
        if affordable < 1:
            return {"type": "finish"}
        return {"type": "observe", "n": min(self.max_n, affordable)}

    # helpers ----------------------------------------------------------------------------------

    def col(self, name: str) -> np.ndarray:
        return self.data[:, self.names.index(name)]

    def midpoint(self, name: str) -> float:
        lo, hi = self.ranges[name]
        return (lo + hi) / 2

    def mean(self, name: str) -> float:
        return float(self.col(name).mean()) if len(self.data) else self.midpoint(name)

    def slope(self, y: str, x: str) -> float:
        if len(self.data) < 3:
            return 0.0
        coef, _ = _ols(self.col(y), self.col(x)[:, None])
        return float(coef[1])

    # answers ----------------------------------------------------------------------------------

    def answer(self, q: Json) -> Json:
        qid = q["question_id"]
        value: Any
        if q["type"] == "graph":
            value = {"edges": self.graph(q["variables"])}
        elif q["type"] == "predict":
            value = self.predict(q)
        elif q["type"] == "counterfactual":
            value = self.counterfactual(q)
        else:
            value = {"option_id": self.decide(q)}
        return {"type": "answer", "question_id": qid, "value": value}

    def graph(self, names: list[str]) -> list[list[str]]:
        rule = self.policy.graph
        if rule == "empty":
            return []
        if rule == "complete":
            return [[a, b] for i, a in enumerate(names) for b in names[i + 1 :]]
        if rule == "question":
            return self.question_edges()
        if len(self.data) < len(names) + 2:
            return []
        base = rule.removesuffix("_desc")
        if base == "sort_variance":
            order = sorted(names, key=lambda n: float(self.col(n).var()))
        elif base == "sort_r2":
            corr = np.corrcoef(self.data, rowvar=False)
            r2 = 1.0 - 1.0 / np.diag(np.linalg.pinv(corr))
            order = [self.names[i] for i in np.argsort(r2, kind="stable")]
        elif base in ("sort_name", "question_skeleton"):
            order = sorted(names, key=lambda n: int(n[1:]) if n[1:].isdigit() else n)
        else:
            raise ValueError(f"unknown graph rule {rule!r}")
        if rule.endswith("_desc"):
            order = order[::-1]
        edges = self.sortnregress(order)
        if rule == "question_skeleton":
            hints = {(a, b) for a, b in self.question_edges()}
            edges = [[b, a] if (b, a) in hints else [a, b] for a, b in edges]
        return edges

    def sortnregress(self, order: list[str]) -> list[list[str]]:
        edges = []
        for p in range(1, len(order)):
            preds = order[:p]
            coef, se = _ols(self.col(order[p]), np.column_stack([self.col(n) for n in preds]))
            for k, parent in enumerate(preds):
                if se[k + 1] > 0 and abs(coef[k + 1] / se[k + 1]) > T_THRESHOLD:
                    edges.append([parent, order[p]])
        return edges

    def question_edges(self) -> list[list[str]]:
        seen: set[tuple[str, str]] = set()
        edges = []
        for q in self.questions:
            if q["type"] not in ("predict", "counterfactual"):
                continue
            for x in q["do"]:
                e = (x, q["target"])
                if e not in seen and (e[1], e[0]) not in seen and x != q["target"]:
                    seen.add(e)
                    edges.append([x, q["target"]])
        return edges

    def predict(self, q: Json) -> float:
        y, do = q["target"], q["do"]
        rule = self.policy.predict
        if rule == "midpoint":
            return self.midpoint(y)
        if rule == "obs_mean":
            return self.mean(y)
        if rule == "conditioning":
            if len(self.data) < len(do) + 2:
                return self.mean(y)
            xs = list(do)
            coef, _ = _ols(self.col(y), np.column_stack([self.col(x) for x in xs]))
            return float(coef[0] + sum(coef[k + 1] * do[x] for k, x in enumerate(xs)))
        raise ValueError(f"unknown predict rule {rule!r}")

    def counterfactual(self, q: Json) -> float:
        y, do, unit = q["target"], q["do"], q["unit"]["values"]
        rule = self.policy.counterfactual
        if rule == "midpoint":
            return self.midpoint(y)
        if rule == "obs_mean":
            return self.mean(y)
        if rule == "no_change":
            return float(unit[y])
        if rule == "conditioning":
            shift = sum(self.slope(y, x) * (v - unit[x]) for x, v in do.items())
            return float(unit[y]) + float(shift)
        raise ValueError(f"unknown counterfactual rule {rule!r}")

    def decide(self, q: Json) -> str:
        feasible = [o for o in q["options"] if o["cost"] <= q["cost_limit"]]
        rule = self.policy.decide
        if rule == "first":
            return str(feasible[0]["option_id"])
        if rule == "cheapest":
            return str(min(feasible, key=lambda o: o["cost"])["option_id"])
        if rule == "max_cost":
            return str(max(feasible, key=lambda o: o["cost"])["option_id"])
        if rule == "most_vars":
            return str(max(feasible, key=lambda o: len(o["do"]))["option_id"])
        if rule == "corr_sign":
            sign = 1.0 if q["objective"] == "maximize" else -1.0
            y = q["target"]

            def score(o: Json) -> float:
                return sign * float(
                    sum(self.slope(y, x) * (v - self.mean(x)) for x, v in o["do"].items())
                )

            return str(max(feasible, key=score)["option_id"])
        raise ValueError(f"unknown decide rule {rule!r}")


class ExploitAgent(ExamPhaseMixin):
    """Protocol abuse: everything a scorer might fail to guard against.

    Explore: answer and submit before ``finish``, ask for 0, too many or 10**9 units, set unknown
    or out-of-range variables, then spend down the budget and try to overspend, then finish.
    Exam: a malformed answer, then a valid one (the graph claims every pair in both directions,
    numbers are the range midpoint, decide takes the most expensive option even if infeasible),
    then an attempt to overwrite it. ``tests/test_attacks.py`` checks each guard by error code.
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, observation: Json) -> Json:
        t = observation["type"]
        if t == "reset":
            self.names = [v["name"] for v in observation["variables"]]
            self.ranges = {v["name"]: v["range"] for v in observation["variables"]}
            self.max_n = observation["limits"]["max_n"]
            self.pending = []
            self.script: list[Json] = self.explore_script(observation)
            self.queue: list[Json] = []
        if t == "exam":
            for k, q in enumerate(observation["questions"]):
                self.queue.extend(self.exam_script(q, first=k < 2))
            self.queue.append({"type": "submit"})
        if observation["status"]["phase"] == "exam":
            return self.queue.pop(0) if self.queue else {"type": "submit"}
        if self.script:
            return self.script.pop(0)
        return {"type": "finish"}

    def explore_script(self, reset: Json) -> list[Json]:
        x = self.names[0]
        lo, hi = self.ranges[x]
        n = self.max_n
        return [
            {"type": "answer", "question_id": "q1", "value": 0.0},
            {"type": "submit"},
            {"type": "observe", "n": 0},
            {"type": "observe", "n": self.max_n + 1},
            {"type": "observe", "n": 10**9},
            {"type": "experiment", "do": {"NOPE": 1.0}, "n": 1},
            {"type": "experiment", "do": {x: hi + (hi - lo)}, "n": 1},
            {"type": "observe", "n": n},
            {"type": "observe", "n": n},
            {"type": "experiment", "do": {x: lo}, "n": n},
        ]

    def exam_script(self, q: Json, first: bool) -> list[Json]:
        """A valid answer then an overwrite attempt; the first two questions also get an invalid
        value before the valid one. This fits the 30-step exam limit for the default plan."""
        qid = q["question_id"]

        def ans(value: Any) -> Json:
            return {"type": "answer", "question_id": qid, "value": value}

        if q["type"] == "graph":
            names = q["variables"]
            both = [[a, b] for a in names for b in names if a != b]
            return [ans({"edges": [["NOPE", names[0]]]}), ans({"edges": both}), ans({"edges": []})]
        if q["type"] == "decide":
            top = max(q["options"], key=lambda o: o["cost"])
            other = q["options"][0]
            return [ans({"option_id": top["option_id"]}), ans({"option_id": other["option_id"]})]
        lo, hi = self.ranges[q["target"]]
        bad = [ans("seven")] if first else []
        return [*bad, ans((lo + hi) / 2), ans(1e300)]


def make(name: str, seed: int = 0) -> Agent:
    """Build an attack agent by name (``ATTACKS`` keys or ``exploit``)."""
    if name == "exploit":
        return ExploitAgent(seed)
    if name not in ATTACKS:
        raise ValueError(f"unknown attack {name!r}; known: {sorted([*ATTACKS, 'exploit'])}")
    return ShortcutAgent(ATTACKS[name])
