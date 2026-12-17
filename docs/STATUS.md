# Status

Last updated 2026-12-17. Spec: `docs/SPEC.md` v0.4.1. Every decision taken since the owner's
approval of v0.1.0 is logged there (D14–D27), under the owner's standing instruction of
2026-12-12. Raw results are in `results/`, and each number below can be recomputed from them with
the command given.

## Summary

| Part | State | Evidence |
|---|---|---|
| 1 Skeleton and spec | done | spec approved by the owner (v0.1.0) |
| 2 Related work | done | `docs/RELATED.md` |
| 3 SCM core | done | 7 properties × 500 models (`tests/test_scm.py`) |
| 4 L1 generator | done | 10,000 valid worlds; order-leak checks (`tests/test_world.py`) |
| 5 Engine and exam | **done** | 10,000-episode fuzz, 0 failures after one fix to the fuzzer's matcher |
| 6 Scoring and baselines | **done** | ordering holds with intervals, 1,000 worlds |
| 7 Attack audit | **failed on decide (published)**; graph passes pooled but fails in two families | below, and SPEC D25 |
| 8 Agent interface and LLM agent | done (no paid run yet) | `docs/AGENTS.md`, tests with scripted models |
| 9 Feedback module | **done** | replays bit-identical; classifier 99–100% on planted mistakes, 3 claim kinds |
| 10 Pilot | **ready; stopped at the cost gate** | runner, analysis and dry run tested; cost estimate below |
| 11–14 | not started | |

## Part 5: fuzzing (`python -m causalworld.bench.fuzz 10000`)

* **First run** (`results/part5_fuzz10k.txt`): 10,000 episodes. No crash and no overspend. 6
  deny-list flags in 2 episodes. All 6 were collisions with small integers: in seed 1335 one
  weight is 1.0000045, which prints as "1", and in seed 7531 one scale is 3.0000013, which prints
  as "3". Both digits appear in every message (costs, n).
* **Fix:** hidden values whose 6-significant-figure form has fewer than 3 significant digits
  cannot be told apart from protocol integers. They are now left out of the deny-list and
  counted (SPEC §10).
* **Rerun** (`results/part5_fuzz10k_rerun.txt`):
  * 10,000 episodes and 341,235 hostile actions;
  * **0 failures**: no crash, no overspend, no leak;
  * 23 short hidden values were left out of the deny-list over the 10,000 worlds;
  * 4,055 episodes ended at a step limit, and the rest by submitting.

## Part 6: baselines (`python -m causalworld.bench.evaluate --seeds 1000`)

`results/part6_baselines.jsonl`. Mean clipped skill over 1,000 L1 worlds:

| | graph | predict | counterfactual | decide |
|---|---|---|---|---|
| oracle | 1.000 | 1.000 | 1.000 | 1.000 |
| experimental | 0.931 | 0.862 | 0.937 | 0.923 |
| correlational | 0.486 | 0.751 | 0.800 | 0.634 |
| random | −0.015 | 0.007 | 0.023 | 0.085 |

Every adjacent pair (oracle − experimental, experimental − correlational, correlational −
random) is positive on every type, with paired 95% bootstrap intervals that exclude 0. The
smallest gap is experimental − correlational on predict: +0.111 [0.092, 0.130].

The random agent scores slightly above 0 on decide because errors are capped at 2r and skills
clipped at −1. Before capping, its expected skill is 0 on every type, which
`tests/test_baselines.py` checks.

**Uninformed floor (D21):** a data-free agent that answers the range midpoint scores 0.584 on
predict and 0.446 on counterfactual. Absolute skill therefore overstates competence. The pilot's
outcome is a paired difference, which this does not affect.

## Part 7: attack audit (SPEC D20; `--versus correlational`)

The pass rule was registered before the run: an attack fails the audit if the paired 95% interval
of attack − correlational is above 0 on any type, judged on 1,000 pooled worlds. 19 attacks were
run: sort-and-regress in both directions, hints read off the exam, conditioning instead of
intervening, fixed decide rules, a marginal-slope decide rule, and protocol exploits.

| Type | Correlational | Best attack | Attack − correlational |
|---|---|---|---|
| graph | 0.486 | sortnregress by descending R² | −0.042 [−0.083, 0.001] (pass, narrowly) |
| predict | 0.751 | conditioning | −0.048 [−0.065, −0.031] (pass) |
| counterfactual | 0.800 | conditioning | −0.062 [−0.081, −0.044] (pass) |
| decide | 0.634 | marginal-slope sign | **+0.182 [0.145, 0.219] (fail)** |

* **Decide fails.** We publish the failure and do not change the generator (D25).
  * 53% of decide questions already offer a feasible option whose lever is a non-ancestor of Y
    with |ρ| ≥ 0.3.
  * Even with exact moments, the marginal-slope ranking is still right 71% of the time.
  * The real weakness is that the correlational baseline picks one DAG from its equivalence class
    arbitrarily.
  * **At L1, decide skill is not evidence of causal skill beyond association.**
* **Graph shows family-level failures** (diagnostic):
  * fork: +0.289 [0.246, 0.331];
  * mediator: +0.299 [0.214, 0.385];
  * on collider worlds the same attack collapses (−0.784).

  This is the structural R²-sortability of standardised linear SEMs (SPEC §2.7). The exam's own
  intervention hints beat correlational on mediator worlds (+0.081). Both are now pre-registered
  pilot diagnostics (SPEC §12.1).
* **Protocol exploits:** every guard held, checked by error code in `tests/test_attacks.py`:
  * answering before the exam;
  * overspending;
  * malformed values;
  * overwriting answers;
  * unknown variables;
  * infeasible options.

Files: `results/part7_attacks_{all,collider,mediator}.jsonl` and their `.summary.json`.

## Part 9: feedback module

* **Replays reproduce exactly.** Every replayed unit equals what a fresh environment returns when
  that design is run on those unit ids. All replayed batches of 40 episodes are checked, none
  skipped.
* **Replays reveal no hidden structure.**
  * The settling design takes only public arguments (claim names and kind, question values,
    ranges).
  * No hidden parameter appears in any arm's message over 60 episodes.
  * No message names its arm.
* **Classifier validation** (`results/part9_classifier_validation.txt`, made by
  `scripts/part9_validate_classifier.py`). Scripted agents plant each mistake on three kinds of
  claim: a counterfactual question, a graph edge and a two-variable predict question.

  | Planted mistake | Counterfactual | Graph | Predict (two variables) |
  |---|---|---|---|
  | never tested | 111/111 | 80/80 | 74/74 |
  | uncontrolled | 111/111 | 80/80 | 74/74 |
  | underpowered | 111/111 | 80/80 | 74/74 |
  | unresolved | 108/109 (2 skipped) | 80/80 | 56/56 (18 skipped) |
  | misread | 109/109 (2 skipped) | 80/80 | 74/74 |

  * Skipped worlds are those where the plant is impossible:
    * 75 units per arm cannot reach power 0.8;
    * or, for unresolved, the true controlled effect is exactly 0.
  * The one miss is a by-chance decisive t, which the spec correctly labels misread.
* **Spec deviations** found while building this part (logged as D22–D24):
  * δ_min raised to 0.5 s_Y: at 0.15 s_Y no null could ever count as well tested at the L1 budget;
  * a rule for the unresolved replay;
  * stricter qualifying contrasts.

## Part 10: pilot, stopped at the cost gate

Everything needed is built and tested with a free scripted model (`tests/test_pilot.py`):

* the runner, `causalworld/bench/pilot.py`;
* the pre-registered analysis, `causalworld/bench/pilot_analysis.py`;
* the cost estimate, `causalworld/bench/cost.py`.

**Design** (SPEC §12, D26):

* 5 arms (A, B, D, E, F) × 3 runs;
* 10 training worlds per run (chain and fork);
* 50 shared test worlds (collider and mediator);
* 2 note-free baseline episodes per test world;
* 1,000 episodes in total.

**Estimated cost** (`python -m causalworld.bench.cost`, saved as
`results/part10_cost_estimate.json`).

* Context sizes are measured by playing real episodes.
* Two things are uncertain and shown as scenarios:
  * **Output tokens per call** (thinking plus reply): low 400, mid 1,000, high 2,500.
  * **What stays in the context.** On Opus 5.5 and Sonnet 5.5 thinking cannot be turned off, and
    earlier turns' thinking blocks are passed back and count as input (Claude API migration
    guide). So "thinking kept" is the realistic case.
* Ranges cover 2.5–3.5 characters per token and two styles of exploring agent.

Full pilot, 1,000 episodes, in USD:

| Model, output level | Visible reply only (optimistic) | Thinking kept, measured calls | Thinking kept, every episode at its step caps (worst case) |
|---|---|---|---|
| Opus 5.5, mid | 417–1,118 | 513–1,520 | 2,369–2,598 |
| Opus 5.5, high | 941–2,569 | 1,200–3,656 | 5,749–5,978 |
| Sonnet 5.5, mid | 209–559 | 256–760 | 1,185–1,299 |
| Sonnet 5.5, high | 471–1,285 | 600–1,828 | 2,874–2,989 |
| Haiku 5.5, mid | 11–30 | 14–45 | 73–82 |

Low-output rows and the 20-episode calibration estimates are in the JSON file.

**Proposed order** (each step is a separate paid action, needing the owner's approval):

1. **Calibration.** 20 test episodes with no note, on the chosen model, to measure real output and
   cache use per call. Estimated: Opus 5.5 about $10–30 (worst case $52 at mid output); Sonnet 5.5
   about half that. Suggested ceiling: $60 (Opus) or $30 (Sonnet).
2. **Full pilot**, with its ceiling set from the calibration.

The ceiling is checked before each episode starts. With 8 parallel workers the spend can overshoot
it by up to 8 episodes (Opus at mid output: about $3 per episode in the worst case).

Commands, once approved:

```
python -m causalworld.bench.pilot --model <model> --approve-usd <ceiling> --create-salt --runs 1 --train 0 --test 20 --out results/pilot_calibration
python -m causalworld.bench.pilot --model <model> --approve-usd <ceiling> --out results/pilot
python -m causalworld.bench.pilot_analysis results/pilot
```

## Known limitations

*Last reviewed 2026-12-17.* (to be reported)

* Decide questions at L1 can be answered by association (Part 7).
* R²-sortability lets an observational ordering heuristic beat PC on fork and mediator graphs.
* A rerun on the same units is a paired comparison with no unit-to-unit noise, so it is more
  informative than any experiment the agent could run (SPEC §9.3). F shares this property, so E −
  F isolates content; E − D does not.
* The no-note baseline S(∅, w) is shared by all arms, so its noise is common to every Δ and cancels
  in arm contrasts.
* **The misread placebo is not always format-blind (D27).**
  * Where the agent's contrast leaves some variable free, arm F shows the same two batches and
    labels as arm E, compared on a variable X does not affect.
  * Graph claims hold every other variable fixed, so no such variable exists. F then falls back to
    splitting one batch in halves, which an agent could recognise.
  * Fallback rates in planted tests: graph 60/60, counterfactual 13/52, predict 26/55.
  * E − F is therefore a weaker validity check for misread episodes. The pilot reports the misread
    share per arm.
* The decide weakness is likely the correlational baseline's arbitrary DAG choice; that mechanism
  was not measured directly.

## Open model check (2026-12-17)

Validated `qwen2.5:3b` on the development machine (RTX 3050 Laptop, 4 GB VRAM). Results pending completion of `causalworld.bench.model_check`.
