# CausalWorldEnv: project instructions

The master brief below is the owner's, saved verbatim on 2026-12-12. On 2026-12-12 the owner
also said: "take the decision all by yourself ... don't wait for my action or idea every time".
So decisions are made autonomously and recorded in the docs/SPEC.md change log. The brief's own
gates still hold:

* show the estimated cost before any paid model run;
* never tune the test set;
* publish negative results.

Current status lives in `docs/STATUS.md`. The approved design is `docs/SPEC.md`, and the review
of related work is `docs/RELATED.md`.

Commands (run from the repo root, using the project venv):

```
.venv/Scripts/python -m ruff check . && .venv/Scripts/python -m ruff format --check .
.venv/Scripts/python -m mypy
.venv/Scripts/python -m pytest
```

---

# CausalWorldEnv: master project prompt

You are my research engineer. Build this project with me, one part at a time.
Be critical: if anything here is ambiguous, scientifically wrong or already done elsewhere,
say so before writing code.

## 1. Mission
A plug-in environment where any AI agent finds cause and effect by experimenting, is examined on
the same hidden world, and can learn from feedback. It must work however the agent is built,
as long as it can exchange text or structured messages.

## 2. Research question
Does COUNTERFACTUAL EXPERIMENT REPLAY (showing an agent what a better experiment would have
revealed in its own world) teach a causal skill that transfers to unseen worlds, better than
scores, error diagnoses or written procedures?

Primary comparison (fix before running): replay vs written procedure, on unseen graph shapes.
This is a hypothesis. A negative result is a valid outcome. Never tune the test set to get a win.

## 3. World
- A structural causal model: a DAG, one equation per variable, seeded noise per unit.
- Fully reproducible from (version, salt, seed, level, skin). Dev salt is public, evaluation salt secret.
- Levels: L1 3-5 variables, linear, all observed. L2 6-12, nonlinear, hidden confounders, noisy
  readings. L3 15-25, soft interventions, costs, trade-offs, shifted mechanisms.
- Skins: anonymous (X1, X2), themed (traffic), misleading (themed names whose true arrows
  contradict common sense).
- No time-series dynamics in v1.
- Reject trivial or broken worlds. Variable order, variance and names must not reveal causal order.

## 4. Episode
1. reset(seed, level, skin) returns variables, ranges, controllable set, costs, budget and goal.
2. EXPLORE: observe(n), experiment(do={var: value, ...}, n), finish().
   One experiment may set several variables, so the agent can hold some fixed.
3. EXAM: questions are generated only now, from a separate random stream.
   - graph: list the direct causal edges
   - predict: the mean of Y under an intervention the agent has not tried
   - counterfactual: for this recorded unit, what would Y have been if X = x?
   - decide: choose the best intervention within a cost limit
4. The environment returns a scorecard.

Example messages:
{"type": "experiment", "do": {"X1": 2.0, "X2": 0.0}, "n": 20}
{"type": "answer", "question_id": "q3", "value": 4.7}

## 5. Scoring
- Report graph (F1, SHD), predict, counterfactual, decide (regret) and budget used separately.
- Per world, for errors: skill = (random_error - agent_error) / (random_error - oracle_error).
  Use the matching higher-is-better form for F1 and utility. Skip questions where the gap is near 0.
- Any single RL reward is a documented weighted mean. Always return the parts too.
- Invalid action: costs budget, explains the error, never crashes. No answer scores 0.

## 6. Baselines (same public interface as user agents)
random; correlational (observational data only); experimental (controlled interventions plus
regression); oracle (knows the true model).

## 7. Feedback module (the research contribution)
From the agent's trajectory, find its first important mistake and classify it:
never tested / tested without control / underpowered / had the evidence but misread it.

Feedback arms:
  A none
  B score only
  C diagnosis: names the mistake type
  D written procedure: fixed generic advice on controlled experiments
  E replay: rerun the SAME units (same noise) under the experiment that would have settled the
    question, at equal cost, shown beside the agent's own result. For a misread, show the right
    comparison on the data it already had.
  F placebo replay: a rerun of an irrelevant experiment, matched in length

After feedback the agent writes a note of at most 300 tokens. Notes carry to later training worlds.
Replay shows evidence, never the graph or equations.

## 8. Study protocol
- Every arm gets the same training worlds, budget, note limit and model settings.
- At test time: feedback OFF, note frozen. Test worlds are never used in training.
- Transfer ladder: new seeds, then new graph shapes, then new mechanisms, then hidden
  confounders, then an external causal benchmark.
- Main metric: skill with note minus skill without, paired on identical test worlds.
  Also report the share of experiments that are properly controlled.
- At least 3 independent training runs per arm. The note varies between runs, so the run is
  a unit of variance, not just the test world.
- Full study: 3 agent designs (tool calling, code writing, reflective memory) on 3 models.
- Report confidence intervals, effect sizes, cost, and every arm, including failed ones.

## 9. Hard rules
- Ground truth never appears in observations, state(), errors, logs or metadata during an episode.
- Counterfactuals reuse the same noise. Ask them only where identifiable.
- Graph scoring penalizes only what the allowed experiments could reveal.
- Hidden confounders are confounded pairs, not directed edges.
- No hand-written evaluation cases. Worlds, questions and answers come from code.
- Never claim causal understanding from reward alone, or novelty without a written comparison.

## 10. Engineering
- Python 3.11+, numpy, pydantic, networkx. Justify every other dependency.
- Layout: causalworld/{core, episode, feedback, agents, server, mcp, bench} and tests/.
- core, episode and feedback import no server or model SDK. One engine, many adapters.
- Property tests across many seeds. No placeholders or fake results.
- Read current official OpenEnv docs before using it. Never guess an API.
- Show me estimated cost before any paid model run.

## 11. Parts (do one, report, wait for my approval)
1. Skeleton and docs/SPEC.md with all schemas and the maths. Done: I approve the spec.
2. Related work: CausaLab, ACDB, CausalGame, Causal Discovery Bench, HExA, ERL, CausalWorld,
   plus a fresh search. Done: docs/RELATED.md states what is and is not new here.
3. SCM core: sample, do, counterfactual. Done: property tests pass on 500 random models.
4. World generator, L1. Done: 10,000 valid worlds, no shortcut beats random.
5. Episode engine and question generator. Done: fuzzing finds no crash, overspend or leak.
6. Scoring and baselines. Done: oracle > experimental > correlational > random on intervention
   questions, over 1,000 seeds with intervals.
7. Attack audit: try to score high without causal reasoning. Done: no attack beats correlational.
8. Agent interface and one LLM agent. Done: a user connects an agent by writing act(observation).
9. Feedback module, arms A-F. Done: replays reproduce exactly and reveal no hidden structure.
10. PILOT: one model, arms A, B, D, E, F. Train on chains and forks, test on unseen mediator and
    collider shapes, 50 test worlds, 3 runs per arm. Do a power analysis from the results.
    STOP and report. We decide together whether to continue, change or publish a negative result.
11. OpenEnv server, Docker and MCP tools. Done: openenv validate passes, parallel sessions isolated.
12. L2, L3 and skins, one per session. Repeat Parts 6 and 7 for each.
13. Full study under Section 8. Done: results and analysis scripts reproduce from raw logs.
14. Paper draft, documentation, Hugging Face release and hidden-salt evaluation.
