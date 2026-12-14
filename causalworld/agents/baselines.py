"""Baseline agents: Random, Correlational, Experimental and Oracle (SPEC §6)."""
"""The four baselines of brief section 6 (docs/SPEC.md section 8).

All of them act only through ``act(observation) -> action`` on the public JSON messages. The
oracle is the one exception: it is also handed the hidden world, and only by the bench harness.
"""

from typing import Any

import networkx as nx
import numpy as np

from causalworld.agents.base import Json
from causalworld.agents.linear import FittedSEM, extend_to_dag, fit_on_graph, pc_cpdag
from causalworld.core.world import World


class ExamPhaseMixin:
    """Collect questions, then answer them one per call, then stop."""

    pending: list[Json]

    def start_exam(self, observation: Json) -> None:
        self.pending = list(observation["questions"])

    def next_answer(self) -> Json:
        if not self.pending:
            return {"type": "submit"}
        return self.answer(self.pending.pop(0))

    def answer(self, question: Json) -> Json:  # pragma: no cover - overridden
        raise NotImplementedError


# RandomAgent uses a fixed seed so evaluations are reproducible
class RandomAgent(ExamPhaseMixin):
    """Random valid exploration, then the random reference answer policy (SPEC section 7.1).

    Its expected skill is 0 by construction, which the Part 6 tests check.
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, observation: Json) -> Json:
        t = observation["type"]
        if t == "reset":
            self.variables = observation["variables"]
            self.pending = []
            self.cost_obs = observation["costs"]["observe_per_unit"]
            self.cost_exp = observation["costs"]["experiment_per_unit"]
            self.max_n = observation["limits"]["max_n"]
        if t == "exam":
            self.start_exam(observation)
        if observation["status"]["phase"] == "exam":
            return self.next_answer()
        remaining = observation["status"]["budget_remaining"]
        if remaining < self.cost_exp or self.rng.uniform() < 0.05:
            return {"type": "finish"}
        if self.rng.uniform() < 0.5:
            n = int(self.rng.integers(1, min(self.max_n, int(remaining // self.cost_obs)) + 1))
            return {"type": "observe", "n": n}
        k = int(self.rng.integers(1, len(self.variables) + 1))
        chosen = self.rng.choice(len(self.variables), size=k, replace=False)
        do = {
            self.variables[i]["name"]: float(self.rng.uniform(*self.variables[i]["range"]))
            for i in chosen
        }
        n = int(self.rng.integers(1, min(self.max_n, int(remaining // self.cost_exp)) + 1))
        return {"type": "experiment", "do": do, "n": n}

    def answer(self, q: Json) -> Json:
        qid = q["question_id"]
        if q["type"] == "graph":
            edges = []
            names = q["variables"]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    r = self.rng.uniform()
                    if r < 0.25:
                        edges.append([names[i], names[j]])
                    elif r < 0.5:
                        edges.append([names[j], names[i]])
            return {"type": "answer", "question_id": qid, "value": {"edges": edges}}
        if q["type"] in ("predict", "counterfactual"):
            lo, hi = next(v["range"] for v in self.variables if v["name"] == q["target"])
            return {"type": "answer", "question_id": qid, "value": float(self.rng.uniform(lo, hi))}
        feasible = [o for o in q["options"] if o["cost"] <= q["cost_limit"]]
        choice = feasible[int(self.rng.integers(len(feasible)))]
        return {"type": "answer", "question_id": qid, "value": {"option_id": choice["option_id"]}}


class CorrelationalAgent(ExamPhaseMixin):
    """Observational data only: PC (Fisher-z), a fixed DAG extension, OLS (SPEC section 8)."""

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha

    def act(self, observation: Json) -> Json:
        t = observation["type"]
        if t == "reset":
            self.names = [v["name"] for v in observation["variables"]]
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
            self.model = self.fit()
        if observation["status"]["phase"] == "exam":
            return self.next_answer()
        affordable = int(observation["status"]["budget_remaining"] // self.cost)
        if affordable < 1:
            return {"type": "finish"}
        return {"type": "observe", "n": min(self.max_n, affordable)}

    def fit(self) -> FittedSEM:
        data = np.asarray(self.rows, dtype=float)
        d = len(self.names)
        undirected, directed = pc_cpdag(data, self.alpha)
        corr = np.abs(np.corrcoef(data, rowvar=False))
        weight = {
            frozenset((i, j)): float(corr[i, j]) for i in range(d) for j in range(d) if i != j
        }
        dag = extend_to_dag(d, undirected, directed, weight)
        return fit_on_graph(self.names, data, [(self.names[a], self.names[b]) for a, b in dag])

    def answer(self, q: Json) -> Json:
        return self.model.answer(q)


class ExperimentalAgent(ExamPhaseMixin):
    """Controlled interventions plus regression (SPEC section 8).

    For each outcome Y it runs several arms that set **every other** controllable variable to a
    randomised low or high level, leaving only Y free. Within those arms Y = c + sum a_jY x_j +
    noise with every x_j imposed, so ordinary least squares of Y on the set values estimates Y's
    direct effects without confounding. Edge X -> Y if |t| > 3. The budget and step limit are
    split equally across outcomes.
    """

    def __init__(self, t_threshold: float = 3.0, seed: int = 0) -> None:
        self.t = t_threshold
        self.seed = seed

    def act(self, observation: Json) -> Json:
        t = observation["type"]
        if t == "reset":
            rng = np.random.default_rng(self.seed)
            self.vars = {v["name"]: v for v in observation["variables"]}
            self.names = [v["name"] for v in observation["variables"]]
            ctrl = [v["name"] for v in observation["variables"] if v["controllable"]]
            per_unit = observation["costs"]["experiment_per_unit"]
            budget = observation["status"]["budget_remaining"]
            steps = observation["limits"]["max_explore_steps"] - 1
            d = len(self.names)
            arms_per_y = max(2, steps // d)
            n = int(min(observation["limits"]["max_n"], budget // (per_unit * arms_per_y * d)))
            self.plan: list[Json] = []
            for y in self.names:
                levers = [x for x in ctrl if x != y]
                levels = rng.integers(0, 2, size=(arms_per_y, len(levers)))
                levels[0], levels[1] = 0, 1  # every lever takes both levels at least once
                for row in levels:
                    do = {
                        x: self.vars[x]["range"][int(k)] for x, k in zip(levers, row, strict=True)
                    }
                    self.plan.append({"type": "experiment", "do": do, "n": max(1, n)})
            self.batches: list[Json] = []
            self.pending = []
        if t == "data":
            self.batches.append(observation["batch"])
        if t == "exam":
            self.start_exam(observation)
            self.model = self.fit()
        if observation["status"]["phase"] == "exam":
            return self.next_answer()
        if self.plan:
            return self.plan.pop(0)
        return {"type": "finish"}

    def fit(self) -> FittedSEM:
        names = self.names
        effects: dict[tuple[str, str], tuple[float, float]] = {}
        intercepts: dict[str, float] = {}
        for y in names:
            levers = [x for x in names if x != y]
            rows = [
                ([b["do"][x] for x in levers], u["values"][y])
                for b in self.batches
                if set(b["do"]) == set(levers)
                for u in b["units"]
            ]
            if len(rows) <= len(levers) + 1:
                intercepts[y] = 0.0
                continue
            x = np.array([r[0] for r in rows], dtype=float)
            yy = np.array([r[1] for r in rows], dtype=float)
            design = np.column_stack([np.ones(len(yy)), x])
            beta, *_ = np.linalg.lstsq(design, yy, rcond=None)
            resid = yy - design @ beta
            dof = len(yy) - design.shape[1]
            s2 = float(resid @ resid) / dof
            cov = s2 * np.linalg.pinv(design.T @ design)
            intercepts[y] = float(beta[0])
            for k, xname in enumerate(levers):
                se = float(np.sqrt(max(cov[k + 1, k + 1], 0.0)))
                tstat = abs(beta[k + 1]) / se if se > 0 else float("inf")
                effects[(xname, y)] = (float(beta[k + 1]), tstat)
        edges = [e for e, (_, tstat) in effects.items() if tstat > self.t]
        g: nx.DiGraph[str] = nx.DiGraph(edges)
        g.add_nodes_from(names)
        while not nx.is_directed_acyclic_graph(g):
            cyc = nx.find_cycle(g)
            weakest = min(cyc, key=lambda e: effects[(e[0], e[1])][1])
            g.remove_edge(weakest[0], weakest[1])
        sem = FittedSEM(names=list(names))
        for child in names:
            ps = sorted(g.predecessors(child), key=names.index)
            sem.parents[child] = ps
            for p in ps:
                sem.coef[(p, child)] = effects[(p, child)][0]
            # refit the intercept with only the retained parents (dropped regressors were ~0)
            levers = [x for x in names if x != child]
            resid = [
                u["values"][child] - sum(sem.coef[(p, child)] * b["do"][p] for p in ps)
                for b in self.batches
                if set(b["do"]) == set(levers)
                for u in b["units"]
            ]
            sem.intercept[child] = float(np.mean(resid)) if resid else intercepts.get(child, 0.0)
        return sem

    def answer(self, q: Json) -> Json:
        return self.model.answer(q)


class OracleAgent(ExamPhaseMixin):
    """Knows the true model. Handed the hidden world by the bench harness only."""

    def __init__(self, world: World) -> None:
        self.world = world

    def act(self, observation: Json) -> Json:
        if observation["type"] == "exam":
            self.start_exam(observation)
        if observation["status"]["phase"] == "exam":
            return self.next_answer()
        return {"type": "finish"}

    def answer(self, q: Json) -> Json:
        w = self.world
        qid = q["question_id"]

        def topo(do: dict[str, float]) -> dict[int, float]:
            return {w.index(k): float(v) for k, v in do.items()}

        if q["type"] == "graph":
            value: Any = {"edges": [list(e) for e in w.named_edges()]}
        elif q["type"] == "predict":
            value = float(w.scm.mean(topo(q["do"]))[w.index(q["target"])])
        elif q["type"] == "counterfactual":
            x = np.array([[q["unit"]["values"][n] for n in w.names]])
            value = float(w.scm.counterfactual(x, topo(q["do"]))[0, w.index(q["target"])])
        else:
            sign = 1.0 if q["objective"] == "maximize" else -1.0
            feasible = [o for o in q["options"] if o["cost"] <= q["cost_limit"]]
            best = max(
                feasible,
                key=lambda o: sign * float(w.scm.mean(topo(o["do"]))[w.index(q["target"])]),
            )
            value = {"option_id": best["option_id"]}
        return {"type": "answer", "question_id": qid, "value": value}
