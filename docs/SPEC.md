# CausalWorldEnv specification  <!-- current version: v0.4.1 --> (v0.4.1)

Status: **APPROVED.** v0.1.0 was approved by the owner on 2026-12-12 (D1–D13). v0.2.0 adds D14–D18,
v0.3.0 adds D19–D21 and v0.4.x adds D22–D27, all decided autonomously under the owner's standing instruction of 2026-12-12
(see the change log). The wire `schema_version` is separate and is still 0.2.0.
This is the reference for Parts 3–10: code follows the spec, not the other way round.

**Change control**

* Any change to an approved section needs your approval. It is then recorded in the change log
  at the end of this document, with a version bump: patch for wording, minor for behaviour.
* "Provisional" sections (§2.5 L2, §2.6 L3, D10) are **not** approved behaviour. They are fixed
  and approved in Part 12, before any L2 or L3 world is generated.
* Parameter values marked "finalised in Part N" (generator ranges in §2.4, L1 defaults in §5.2)
  may be tuned in that part, to meet its done-criterion. Each change is reported and logged.
* The proposals in `docs/RELATED.md` §6 were decided in v0.2.0 (D14–D18).

Implemented so far: schemas, SCM core, L1 generator, episode engine, exam, scoring, baselines and
the attack audit, the LLM agent and the feedback module (Parts 1–9). Progress and results: `docs/STATUS.md`.

Every choice the brief left open is marked **Decision Dn**, together with the option chosen.

Every JSON example labelled `<!-- example: Model -->` is validated against its schema by
`tests/test_spec_examples.py`, so the examples and the code cannot drift apart.

---

## 1. Deviations from the brief and open decisions

| # | Brief says | This spec does | Why |
|---|---|---|---|
| D1 | World reproducible from (version, salt, seed, level, skin) | Structure and equations come from (version, salt, seed, level). The skin only maps names | The same world can then be run under every skin, which gives a clean skin ablation |
| D2 | "Seeded noise per unit" | Every observe or experiment call draws **fresh** unit indices. Units are reused only by feedback replays | If units could be reused during exploration, the agent could read individual effects with no noise (§3.4) |
| D3 | Predict asks about "an intervention the agent has not tried". Counterfactuals use "this recorded unit" | Questions are a pure function of the world and the exam stream and **never depend on the trajectory**. Counterfactual units are fresh exam units. "Near-tried" predict questions are flagged for a secondary analysis | Paired comparisons across agents and arms need identical exams, and an agent must not be able to steer its own exam |
| D4 | "No answer scores 0" | On a 0–1 **points** scale, a missing answer gets 0 points, which is the minimum (skill −1) | If a missing answer scored as random (skill 0), skipping would beat answering worse than random |
| D5 | Note of at most 300 tokens | At most 300 whitespace-separated words **and** 2,400 characters | Token counts differ between models, and the limit must be the same in every arm |
| D6 | Feedback arms A–F | The agent-facing message carries **no arm label**. The harness logs the arm | Otherwise the placebo (F) is told apart from the real replay (E) by its label |
| D7 | Train on chains and forks, test on mediators and colliders | Families are defined by in-degree (§2.7). Train: every node has in-degree ≤ 1. Test: some node has in-degree ≥ 2 | A chain contains a mediator, so the families as named overlap. These definitions are disjoint |
| D8 | L1 is linear | L1 is linear with **Gaussian** noise | Non-Gaussian linear models can be identified from observational data alone (LiNGAM), which would make experiments unnecessary |
| D9 | — | At L1 every variable is controllable. Budget is counted in units of cost, per sample | Keeps the pilot simple. The general rules still apply at L2 and L3 |
| D10 | "Shifted mechanisms" at L3 | **Open question, to be settled in Part 12** | The brief does not say whether the shift happens within an episode (transport) or between worlds |
| D11 | Dev salt is public | Every world used in a study, **training worlds included**, uses a non-public salt | Given the dev salt and a seed, an agent that can run code could rebuild the world |
| D12 | — | The scorecard contains no ground-truth fields. Truth goes to a separate harness-only file after the episode. The copy shown to agents (arms B–F) keeps only the per-type aggregates: its `questions` list is empty | A per-question error $\lvert\hat y-y^\ast\rvert/s_Y$ together with the agent's own $\hat y$ would reveal $y^\ast$ up to sign. Training worlds are never reused, so this is about stating the rule honestly, not about closing an exploitable leak |
| D13 | Ranges are given at reset | Ranges are **asymmetric** around the mean: $[\mu - a\tau, \mu + b\tau]$ with $a, b \sim \mathcal U[2,4]$ drawn independently | A symmetric range $\mu\pm3\tau$ would give away the observational mean (the midpoint) and the sd (width/6). "Answer the midpoint" would then be exactly right on every predict question about a non-descendant, at zero cost |
| D14 | Research question in brief §2 | **Primary contrast:** $D_E - D_D$ only. **Validity check (pre-registered):** $D_E - D_F$ (§12.1) | `docs/RELATED.md` §5: Causal Discovery Bench already shows a procedure installs controlled experimentation within an episode. The open question is what survives once feedback is removed |
| D15 | Four mistake types | Five, aligned with Causal Discovery Bench App. G: adds **unresolved** (§9.2). Credited in code and paper | The taxonomy is theirs. "Unresolved" separates bad luck in well-powered data from genuine misreading |
| D16 | Arm D: "fixed generic advice" | Keep our six-step text (§9.4). It covers the same steps as Causal Discovery Bench's strategy module S1 (observe, controlled contrast, hold others fixed, power, check) | Our interface differs from theirs (multi-variable do, four question types), so their wording would not fit verbatim |
| D17 | Baselines | Keep the four. The `experimental` baseline is our analogue of their "reference statistician". ACDB's PC + greedy is not added: at L1 every variable is controllable, so the experimental baseline dominates it | Scope |
| D18 | Name | Keep the package name `causalworld` until Part 14, then choose a distinct public name | "CausalWorld" is an existing benchmark (`docs/RELATED.md` §6.5) |
| D19 | `experimental` baseline (§8) | For each outcome $Y$: several arms that set **every other** controllable variable to a randomised lo/hi level (first two arms all-lo and all-hi), then OLS of $Y$ on the set values; edge if $\lvert t\rvert > 3$; cycles broken at the weakest $\lvert t\rvert$ | The v0.2.0 design, "do($X$ = lo/hi) with all other controllable variables at their midpoints", also fixes $Y$ at L1, where every variable is controllable, so it measured nothing (40 seeds: graph skill −0.32, predict −0.34). Recorded so the old numbers are not lost |
| D20 | Part 7 done-criterion "no attack beats correlational" | **Pre-registered before the 1,000-seed audit:** an attack beats `correlational` on a metric (graph, predict, counterfactual, decide; composite is not used) if the paired 95% bootstrap interval of attack − correlational over 1,000 worlds has its lower bound above 0. Pooled over families is primary; per-family and collider/mediator-only runs are diagnostic. A failure is answered only by a logged generator change followed by a full rerun, or by publishing the failure. Attacks are never weakened and the baseline is never tuned to pass | Makes the criterion testable and closes the forking paths |
| D21 | Skill reference (brief §5) | Unchanged: the uniform-in-range random answer. Every report also states the **uninformed floor**, the skill of the data-free midpoint answer (1,000 seeds at L1: predict 0.584, counterfactual 0.446, decide 0.123 with the first feasible option, graph −0.335 with the empty graph) | Any sensible constant beats a uniform guess, so absolute skill overstates competence. The primary contrast is a paired difference, which this reference does not affect except through clipping |
| D22 | §9.2 $\delta_{\min} = 0.15\,s_Y$ | $\delta_{\min} = 0.5\,s_Y$ | At the L1 budget an agent can afford at most about 75 experimental units per arm, so SE ≈ $0.16\,s_Y$ when $\mathrm{Var}(Y\mid do) \approx s_Y^2$. Power at $0.15\,s_Y$ is then about 0.18, so a true null could never count as well tested and every wrong null claim would be labelled underpowered. At $0.5\,s_Y$ power is about 0.86. Decided from budget arithmetic before any classification result |
| D23 | §9.3 replays for `unresolved` (added in D15, without a replay rule) | A rerun at the cost of the agent's best qualifying contrast, as for `underpowered` | The agent ran a well-sized contrast that did not settle the question; more paired evidence on the same units is the natural replay |
| D24 | §9.2 qualifying contrast | Both batches set the **same variables**, at equal values except $X$ (any common value: $Z$ need not be at the question's values) | A contrast that varies $X$ and $W$ together is not a controlled contrast of $X$, even when $Z = \varnothing$. In a linear model the controlled effect does not depend on the level at which $Z$ is held |
| D25 | Part 7 outcome | **Published failure on decide** (pooled, D20): `decide_corr_sign` − correlational = +0.182 [0.145, 0.219]. No generator change: 53% of decide questions already contain a feasible option whose lever is a non-ancestor of $Y$ with $\lvert\rho\rvert \ge 0.3$, and a marginal-slope ranking with exact moments is still right 71% of the time. The weakness is likely the correlational baseline's arbitrary choice of one DAG from its equivalence class (not measured directly), so a trap rule would only target the attack. Graph passes pooled (`sort_r2_desc` −0.042 [−0.083, 0.001]) but fails in the fork (+0.289) and mediator (+0.299) diagnostics, through the structural $R^2$-sortability (§2.7) | Consequences: decide skill at L1 is not read as evidence of causal skill beyond association; the pilot pre-registers per-type and per-family reporting and the diagnostics in §12.1 |
| D26 | Pilot details the brief leaves open (§12.2) | 10 training worlds per run, alternating chain and fork. Within a run index every arm sees the same training worlds; each run index has its own set, so run variance includes training-world sampling. 50 test worlds, alternating collider and mediator, shared by every arm and run. $S(\varnothing, w)$ is the mean of 2 note-free episodes per test world. Salts: `<secret>/train` and `<secret>/test` from `secrets/pilot.salt` (D11). The note is written in the same conversation as the episode, as the reply to the feedback message. Paid runs need an explicit USD ceiling and stop starting new episodes when the metered spend reaches it | Fixes every free choice before any paid call; cost is set by the training size, so it is reported with the estimate |
| D27 | §9.3 placebo for `misread` | Same format as the real reanalysis: the same two agent batches, groups labelled by batch id, compared on V, a variable X does not affect (not Y, set in neither batch), drawn on the feedback stream. If no such V exists, the larger batch is split in halves (a visibly different format) | The v0.4.0 placebo always used the half split, which an agent could tell from a real reanalysis by format alone. **Residual limitation:** for graph claims every other variable is held in the contrast, so no V exists and the fallback is always used. In planted tests: graph 60/60, counterfactual 13/52 and predict 26/55 fell back. E − F is therefore not format-blind for misread episodes, and the pilot reports the share of misread episodes per arm |

---

## 2. Causal model

### 2.1 General structural causal model

A world is $\mathcal M = (V, L, G, F, P_\varepsilon, P_\eta)$:

* $V = \{V_1,\dots,V_d\}$: observed variables. $L = \{L_1,\dots,L_m\}$: hidden confounders ($m=0$ at L1).
* $G$: a DAG over $V \cup L$. Each $L_k$ has no parents and exactly two observed children.
* $F$: one **additive-noise** equation per observed variable,
  $$V_i = f_i\big(V_{\mathrm{pa}(i)}\big) + h_i\big(L_{\mathrm{pa}_L(i)}\big) + \sigma_i\,\varepsilon_i,\qquad \varepsilon_i \sim \mathcal N(0,1)\ \text{i.i.d.}$$
* Readings: the agent sees $R_i = V_i + \kappa_i\,\eta_i$, where $\eta_i \sim \mathcal N(0,1)$ is drawn fresh for every reading. $\kappa_i = 0$ at L1.
* $u_i := h_i(L) + \sigma_i\varepsilon_i$ is the unit's **total exogenous term** for $V_i$.

All values are reported to the agent rounded to 6 significant figures. Ground truth for
counterfactual questions is computed from the rounded record the agent is shown (§2.3).

**Graph presented for scoring** (latent projection): a directed edge $V_j \to V_i$ for each
$j \in \mathrm{pa}(i)$, and a confounded (bidirected) pair $\{V_i, V_j\}$ for each $L_k$ with
children $V_i, V_j$. Confounded pairs are never scored as directed edges.

### 2.2 Interventions

A hard intervention $\mathrm{do}(V_S = s)$ replaces $f_i + h_i + \sigma_i\varepsilon_i$ by the
constant $s_i$ for each $i \in S$. One experiment may set several variables at once.
A soft intervention (L3 only, provisional) replaces $f_i$ by $f_i + \delta_i$.

**Linear closed form (L1).** Write $X = c + A^\top X + D\varepsilon$ with $A_{ji}$ the coefficient of
parent $j$ in the equation for $i$, and $D = \mathrm{diag}(\sigma)$. For $\mathrm{do}(X_S = s)$, let
$A_S$ be $A$ with the columns $i \in S$ set to zero, $c_S$ be $c$ with $c_i \leftarrow s_i$ for
$i\in S$, and $D_S$ be $D$ with $\sigma_i \leftarrow 0$ for $i \in S$. Then
$$X = (I - A_S^\top)^{-1}(c_S + D_S\varepsilon),\qquad
\mathbb E[X\mid\mathrm{do}] = (I - A_S^\top)^{-1}c_S,\qquad
\mathrm{Cov}[X\mid\mathrm{do}] = (I - A_S^\top)^{-1}D_S^2(I - A_S^\top)^{-\top}.$$
Nonlinear levels compute interventional means by Monte Carlo on $N_{\text{ref}} = 200{,}000$ units
from the `reference` stream (§3). If the Monte Carlo standard error exceeds $0.01\,s_Y$, $N_{\text{ref}}$ is doubled.

### 2.3 Counterfactuals

For a unit with fully observed, noise-free record $x$, Pearl's three steps are:

1. **Abduction:** $\hat u_i = x_i - f_i(x_{\mathrm{pa}(i)})$ for every observed $i$. Under additive noise this recovers the total exogenous term exactly, latent contribution included.
2. **Action:** apply $\mathrm{do}(X_S = s)$.
3. **Prediction:** in topological order, $x'_i = s_i$ for $i \in S$, and $x'_i = f_i(x'_{\mathrm{pa}(i)}) + \hat u_i$ otherwise. Non-descendants of $S$ keep their factual values.

Linear check (a property test in Part 3): $x' = (I - A_S^\top)^{-1}(c_S + \hat u_S)$, where
$\hat u_S$ equals $\hat u$ with entries $i \in S$ set to zero. For a single intervention,
$y' = y + T_{XY}(s - x_X)$, where $T$ is the total-effect matrix.

**When a counterfactual question may be asked** (brief §9: "only where identifiable"). A question
$(\mathrm{do}(X_S = s), Y)$ is allowed only if every node $W$ in
$\mathcal P = (\mathrm{De}(S) \cap \mathrm{An}(Y)) \cup \{Y\}$ satisfies all of:

* (a) $W$ is observed and $\kappa_W = 0$;
* (b) its equation is additive in $u_W$;
* (c) $f_W$, up to a constant, can be identified from the allowed experiments. This holds when every observed parent of $W$ is controllable (jointly intervening on them identifies $f_W$ up to a constant), or when $u_W$ is independent of $V_{\mathrm{pa}(W)}$ (no hidden confounder links $W$ to $\mathrm{An}(\mathrm{pa}(W)) \cup \mathrm{pa}(W)$);
* (d) the factual and counterfactual parent values lie inside the variables' ranges.

Every L1 question satisfies these conditions.

### 2.4 L1 world generation (parameters final in Part 4)

1. $d \sim \mathcal U\{3,4,5\}$. Draw a shape family (§2.7), uniformly unless the caller fixes it, then a weakly connected DAG $G$ from that family:
   * **chain:** a uniformly random ordering of the nodes, joined into a path;
   * **fork:** a random recursive tree (each node after the first picks a parent uniformly among earlier nodes in a random ordering), rejected if it is a path;
   * **collider, mediator:** rejection sampling from the base distribution "random ordering, each forward pair an edge with probability 1/2", conditioned on weak connectivity and on the family.
2. **Standardised linear-Gaussian SEM** in topological order. Roots: $Z_i = \varepsilon_i$. For a non-root $i$:
   * draw raw weights $w_{ji} = \pm u$ with $u \sim \mathcal U[0.5, 1.5]$ and a random sign;
   * draw an explained fraction $\rho_i \sim \mathcal U[0.25, 0.75]$, independent of depth;
   * set $\beta_{\cdot i} = w_{\cdot i}\sqrt{\rho_i / w_{\cdot i}^\top \Sigma_{\mathrm{pa}} w_{\cdot i}}$ and the noise sd to $\sqrt{1 - \rho_i}$.

   Here $\Sigma_{\mathrm{pa}}$ is the covariance of the parents, which are already standardised. This gives $\mathrm{Var}(Z_i) = 1$ for every $i$.
3. **Display transform:** $X_i = \mu_i + \tau_i Z_i$, with $\mu_i \sim \mathcal U[-10, 10]$ and $\log\tau_i \sim \mathcal U[\log 0.5, \log 5]$, drawn independently of the causal order. This gives $a_{ji} = \tau_i\beta_{ji}/\tau_j$, $c_i = \mu_i - \sum_j a_{ji}\mu_j$ and $\sigma_i = \tau_i\sqrt{1-\rho_i}$.
4. **Range (D13):** $[\mu_i - a_i\tau_i,\ \mu_i + b_i\tau_i]$, with $a_i, b_i \sim \mathcal U[2,4]$ drawn independently, so neither the midpoint nor the width gives away $\mu_i$ or $\tau_i$. The scale used for scoring is $s_i = \tau_i$, the observational sd, which is never shown to the agent.
5. **Names:** variables are presented in a random permutation drawn from the `world` stream. Under the anonymous skin they are named `X1..Xd` in permutation order.

### 2.5 L2 (provisional)

* $d \in [6, 12]$.
* $f_i(x) = c_i + \sum_j a_{ji}\, g_{ji}(x_j)$, with each $g$ drawn from {identity, $\tanh(x/\lambda)$, centred softplus, $x\lvert x\rvert/\lambda$}.
* 1–3 hidden confounders, each with $h_i(L) = b_i L$.
* $\kappa_i > 0$ on a random subset of variables.
* **Open (same reasoning as D8):** nonlinear additive-noise models can often be identified from observational data alone (Hoyer et al. 2009). Part 12 must check whether an observational ANM learner makes L2 experiments unnecessary, and if it does, change the mechanism or noise families.
* Standardisation uses the Monte Carlo reference sample.
* Graph scoring with latents uses the equivalence class of the latent projection under the allowed interventions. It is computed by brute force for $d \le 7$, and the general method is fixed in Part 12.

### 2.6 L3 (provisional)

* $d \in [15, 25]$.
* Soft interventions.
* Costs per variable (`intervention_cost`).
* `decide` utility trades off two targets: $U = \mathbb E[Y_1] - \lambda\,\mathbb E[Y_2]$.
* "Shifted mechanisms": see D10.

### 2.7 Validity and anti-shortcut rules (enforced in Part 4)

A world is rejected and redrawn if any of these fail:

* **Faithfulness margin:** every edge has $\lvert\beta_{ji}\rvert \ge 0.15$, and every ancestor pair $(j, i)$ has a standardised total effect $\lvert T^{std}_{ji}\rvert \ge 0.10$. This prevents path cancellation.
* **Connectivity:** $G$ is weakly connected and has at least $d - 1$ edges.
* **Non-trivial exam:** every question passes the gap test (§7.5).
* **No order leakage:**
  * variable order and names are independent of the topological order (by construction);
  * the observational variance of $Z$ is identical for every variable, and the display scale is random;
  * Part 4 tests that, over 10,000 worlds, varsortability and name/range sortability are within $0.5 \pm 0.03$. $R^2$-sortability (Reisach et al. 2023) cannot be fixed this way: it is structural (about 0.12 on forks, 0.50 on chains, 0.67 on colliders, since a root has $R^2$ only from its children). It is pinned per family in a test and attacked directly in Part 7.
  * Part 7 attacks with sortnregress (order, then regress each variable on its predecessors). Regression alone earns skeleton credit, so the criterion is not "no better than random": it is that no ordering, in either direction, beats `correlational` (D20).

**Shape families (D7)**, for $d \le 5$:

| Family | Definition | Split |
|---|---|---|
| chain | every in-degree ≤ 1 and every out-degree ≤ 1 | train |
| fork | every in-degree ≤ 1, some out-degree ≥ 2 (an out-tree that is not a chain) | train |
| collider | some in-degree ≥ 2, and no node $i$ with parents $j,k$ such that $j \to k$ | test |
| mediator | some node $i$ with parents $j, k$ such that $j \to k$ (a shielded triad $j\to k\to i$, $j\to i$) | test |

The families are disjoint and cover every connected DAG.
Train graphs never contain a node with two parents. Chains still need controlled experiments,
because "is there a direct edge X1→X3 in X1→X2→X3?" can only be settled by holding X2 fixed.

---

## 3. Reproducibility and seeding

### 3.1 World key

`WorldKey = (version, salt, seed, level)` plus `skin` for naming (D1). `version` is the **world
version** `WORLD_VERSION` in `causalworld/core/seeding.py`, not the package version. It fixes the
generator parameters: changing the generator means bumping it.

### 3.2 Derivation

$$K = \mathrm{int}\Big(\mathrm{SHA256}\big(\texttt{canonical\_json}\{\text{version}, \text{salt}, \text{seed}, \text{level}\}\big)\Big)$$
Each named stream gets its own generator:
`Generator(PCG64(SeedSequence(entropy=K, spawn_key=(STREAM_ID, *index))))`.

| Stream | ID | Index | Used for |
|---|---|---|---|
| `world` | 1 | – | graph, equations, permutation, ranges |
| `units` | 2 | unit index $u$ | $\varepsilon$ and latent $L$ for unit $u$ |
| `readings` | 3 | reading counter | measurement noise $\eta$ |
| `exam` | 4 | – | questions, exam units |
| `exam_units` | 5 | exam unit index | noise for exam units |
| `reference` | 6 | – | Monte Carlo ground truth, random-F1 reference |
| `names` | 7 | skin id | skin name assignment |
| `feedback` | 8 | episode index | placebo choice |

The dev salt is `"causalworld-dev-v0"` and is public. Evaluation and study salts are 32 random
bytes kept in `secrets/`, which git ignores (D11).

### 3.3 Cross-version stability

The PCG64 bit stream is stable, but numpy does not promise that its distribution methods
(for example normal sampling) stay identical across versions (NEP 19). So:

* the numpy version range is pinned in `pyproject.toml`;
* Part 3 adds golden-world fingerprints (hashes of sampled values for fixed keys), and CI fails if they change;
* a numpy upgrade that breaks the fingerprints requires a version bump.

### 3.4 Units (D2)

Each episode keeps a counter of unit indices. A batch of $n$ allocates the next $n$ indices, and
unit $u$'s exogenous noise is a pure function of $(K, u)$. Unit ids are shown as `u<index>` and
carry no information. Only a feedback **replay** evaluates already-used indices under a new design.

---

## 4. Skins

Skins rename variables only (D1):

* `anonymous`: `X1..Xd`.
* `themed`: names and labels drawn from a domain vocabulary, for example traffic, assigned without regard to structure.
* `misleading`: themed names chosen so that common sense suggests arrows that contradict the true graph.

Name lists and the misleading-assignment rule are fixed in Part 12. Names never encode order.

---

## 5. Episode protocol

### 5.1 State machine

```
reset ──► EXPLORE ──finish / explore step limit──► EXAM ──submit / all answered / exam step limit──► DONE
```

| Phase | Allowed actions | Anything else |
|---|---|---|
| EXPLORE | `observe`, `experiment`, `finish` | `wrong_phase` error |
| EXAM | `answer`, `submit` | `wrong_phase` error |
| DONE | none | `wrong_phase` error, no charge |

* **Step limits.** If the explore step counter reaches `max_explore_steps`, the next action is
  not executed. The environment moves to EXAM and returns `ExamObservation` with
  `reason = "step_limit"`. Exam step limits work the same way.
* **Errors.** Every action, valid or not, uses one step. `step()` never raises.
* **Termination.** Because every action uses a step, every episode ends in at most
  `max_explore_steps + max_exam_steps + 1` calls.

### 5.2 Costs and budget (D9)

* `observe(n)` costs $n \cdot c_{\text{obs}}$.
* `experiment(do, n)` costs $n\,(c_{\text{exp}} + \sum_{i\in\text{do}} c_i)$. At L1, $c_i = 0$, so holding extra variables fixed is free.
* An invalid action costs $\min(c_{\text{inv}}, \text{remaining})$.
* An action whose cost exceeds the remaining budget is rejected with `over_budget`. No data is drawn and the invalid cost is charged.
* `finish`, `answer` and `submit` are free.

L1 defaults (finalised in Part 5):

| Parameter | Value |
|---|---|
| $c_{\text{obs}}$ | 1 |
| $c_{\text{exp}}$ | 2 |
| $c_{\text{inv}}$ | 1 |
| budget | 300 |
| `max_n` | 100 |
| `max_explore_steps` | 40 |
| `max_exam_steps` | 30 |
| exam plan | 1 graph, 4 predict, 3 counterfactual, 2 decide |

### 5.3 Validation order and error codes

Semantic checks run in a fixed order. The first failure produces the error:

1. JSON parse and schema → `malformed`
2. phase → `wrong_phase`
3. variable names → `unknown_variable`
4. controllable → `not_controllable`
5. value in range → `out_of_range`
6. $1 \le n \le$ `max_n` → `bad_n`
7. cost → `over_budget`

In EXAM:

1. question id → `unknown_question`
2. not yet answered → `already_answered`
3. answer type matches the question type → `wrong_answer_type`
4. known option → `invalid_option`

Error messages are fixed templates that may quote only the agent's own input and public facts
(names, ranges, costs, budget).

### 5.4 Messages (agent → environment)

<!-- example: ObserveAction -->
```json
{"type": "observe", "n": 30}
```

<!-- example: ExperimentAction -->
```json
{"type": "experiment", "do": {"X1": 2.0, "X2": 0.0}, "n": 20}
```

<!-- example: FinishAction -->
```json
{"type": "finish"}
```

Answers. `value` is a number (predict, counterfactual), a graph, or an option id (decide):

<!-- example: AnswerAction -->
```json
{"type": "answer", "question_id": "q3", "value": 4.7}
```

<!-- example: AnswerAction -->
```json
{"type": "answer", "question_id": "q1", "value": {"edges": [["X1", "X2"], ["X2", "X3"]], "confounded": []}}
```

<!-- example: AnswerAction -->
```json
{"type": "answer", "question_id": "q9", "value": {"option_id": "o2"}}
```

<!-- example: SubmitAction -->
```json
{"type": "submit"}
```

### 5.5 Messages (environment → agent)

Every observation carries `status`. `ResetObservation` says everything the agent may know at the start:

<!-- example: ResetObservation -->
```json
{
  "type": "reset",
  "schema_version": "0.2.0",
  "episode_id": "ep-7f3a91",
  "level": 1,
  "skin": "anonymous",
  "variables": [
    {"name": "X1", "label": "X1", "range": [-6.2, 9.4], "controllable": true, "intervention_cost": 0.0},
    {"name": "X2", "label": "X2", "range": [1.1, 4.3], "controllable": true, "intervention_cost": 0.0},
    {"name": "X3", "label": "X3", "range": [-14.0, 16.0], "controllable": true, "intervention_cost": 0.0}
  ],
  "costs": {"observe_per_unit": 1.0, "experiment_per_unit": 2.0, "invalid_action": 1.0},
  "limits": {"max_n": 100, "max_explore_steps": 40, "max_exam_steps": 30},
  "exam_plan": {"graph": 1, "predict": 4, "counterfactual": 3, "decide": 2},
  "goal": "Find out how these variables cause each other by observing and experimenting. After you finish you will be asked: the direct causal edges, the mean of a variable under new interventions, what a given unit's value would have been under an intervention, and which intervention is best within a cost limit.",
  "status": {"phase": "explore", "step": 0, "steps_remaining": 40, "budget_total": 300.0, "budget_remaining": 300.0}
}
```

Data. Every variable is reported for every unit, including the intervened variables (which equal their set values):

<!-- example: DataObservation -->
```json
{
  "type": "data",
  "status": {"phase": "explore", "step": 3, "steps_remaining": 37, "budget_total": 300.0, "budget_remaining": 252.0},
  "batch": {
    "batch_id": "b3",
    "kind": "experiment",
    "do": {"X1": 2.0, "X2": 0.0},
    "n": 2,
    "cost": 4.0,
    "units": [
      {"unit_id": "u41", "values": {"X1": 2.0, "X2": 0.0, "X3": 5.81223}},
      {"unit_id": "u42", "values": {"X1": 2.0, "X2": 0.0, "X3": 3.90471}}
    ]
  }
}
```

Errors:

<!-- example: ErrorObservation -->
```json
{
  "type": "error",
  "status": {"phase": "explore", "step": 4, "steps_remaining": 36, "budget_total": 300.0, "budget_remaining": 251.0},
  "error": {"code": "out_of_range", "message": "X2 = 9.0 is outside its allowed range [1.1, 4.3].", "cost_charged": 1.0}
}
```

---

## 6. Exam and question generation

### 6.1 Principles (D3)

* Questions are generated only once `finish` is processed. They are a deterministic function of the world and the `exam` stream, and do not depend on the trajectory. Every agent and arm on a world gets the identical exam.
* Questions are never present in any earlier message, log line or `state()`.
* Analysis flag: a predict question is **near-tried** if the agent ran an experiment with the same target set and every value within $0.1\,s$ of the question's. Secondary analyses drop flagged questions.

### 6.2 Generators (L1 defaults)

| Type | Generation |
|---|---|
| graph | One question over all observed variables. `ask_confounded` is false at L1 |
| predict | $\lvert S\rvert \sim \mathcal U\{1,2\}$ from the controllable set; values $\sim \mathcal U(\text{range})$; target $Y \notin S$, taken from $\mathrm{De}(S)$ with probability 0.75, otherwise from the non-descendants (if any). Truth: $y^\ast = \mathbb E[Y\mid\mathrm{do}(S=s)]$ |
| counterfactual | A fresh exam unit (`e<k>`) drawn observationally and shown in full; single $X$; $x' \sim \mathcal U(\text{range})$; $Y \ne X$, from $\mathrm{De}(X)$ with probability 0.75. Truth: $y^\ast$ from §2.3, using the displayed (rounded) record. Only identifiable questions (§2.3) |
| decide | Target $Y$, objective maximize (or minimize, with probability 0.5). 5 options, each a do on 1–2 controllable variables other than $Y$, with values from {lo, mid, hi} of the ranges and costs drawn from {1,2,3}. `cost_limit` is set so that exactly 3 options are feasible, and at least one infeasible option beats the best feasible one. $U(o) = \pm\mathbb E[Y\mid\mathrm{do}(o)]$ |

<!-- example: ExamObservation -->
```json
{
  "type": "exam",
  "status": {"phase": "exam", "step": 0, "steps_remaining": 30, "budget_total": 300.0, "budget_remaining": 112.0},
  "reason": "finished",
  "questions": [
    {"type": "graph", "question_id": "q1", "variables": ["X1", "X2", "X3"], "ask_confounded": false},
    {"type": "predict", "question_id": "q2", "do": {"X2": 3.5}, "target": "X3"},
    {"type": "counterfactual", "question_id": "q6", "unit": {"unit_id": "e0", "values": {"X1": 1.2034, "X2": 2.551, "X3": 4.0127}}, "do": {"X1": -3.0}, "target": "X3"},
    {"type": "decide", "question_id": "q9", "target": "X3", "objective": "maximize", "cost_limit": 2.0,
     "options": [
       {"option_id": "o1", "do": {"X1": 9.4}, "cost": 1.0},
       {"option_id": "o2", "do": {"X2": 1.1}, "cost": 2.0},
       {"option_id": "o3", "do": {"X1": -6.2, "X2": 4.3}, "cost": 3.0},
       {"option_id": "o4", "do": {"X2": 4.3}, "cost": 1.0},
       {"option_id": "o5", "do": {"X1": 1.6, "X2": 2.7}, "cost": 3.0}
     ]}
  ]
}
```

(The example is truncated to one question per type.)

<!-- example: AnswerAckObservation -->
```json
{
  "type": "answer_ack",
  "status": {"phase": "exam", "step": 1, "steps_remaining": 29, "budget_total": 300.0, "budget_remaining": 112.0},
  "question_id": "q2",
  "unanswered": ["q1", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10"]
}
```

Answers are final: a second answer to the same question gets `already_answered`.
A decide answer naming an infeasible option is accepted, and scored as a missing answer (§7.4).

<!-- example: EndObservation -->
```json
{
  "type": "end",
  "status": {"phase": "done", "step": 10, "steps_remaining": 20, "budget_total": 300.0, "budget_remaining": 112.0},
  "reason": "all_answered",
  "unanswered": []
}
```

---

## 7. Scoring

### 7.1 Overview

Each question type is scored on its own natural metric, then converted to a **skill**:
$$\text{lower is better:}\quad \text{skill} = \frac{r - a}{r - o},\qquad \text{higher is better:}\quad \text{skill} = \frac{a - r}{o - r}$$
where $a$ is the agent's score, $r$ the random reference and $o$ the oracle's score.
Skill is 1 for the oracle and 0 for random play. After clipping it is bounded below by −1.
**Points** $= (\mathrm{clip}(\text{skill}, -1, 1) + 1)/2 \in [0,1]$. A missing answer gets 0 points (D4).

**Random reference** (D4). This is the analytic expected score of the `random` baseline's
answer policy, which has no variance of its own:

* numeric answers: $\hat y \sim \mathcal U[\mathrm{lo}_Y, \mathrm{hi}_Y]$;
* graph: each unordered pair independently none (1/2), $a\to b$ (1/4), $b \to a$ (1/4);
* decide: a uniform choice among the feasible options.

### 7.2 Graph

**Identifiable target.** Let $\mathcal I = \{I : I \subseteq K\}$, where $K$ is the controllable set
($\emptyset \in \mathcal I$). Two DAGs are indistinguishable under $\mathcal I$ iff, for every $I \in \mathcal I$,
their post-intervention graphs have the same skeleton and v-structures (Hauser & Bühlmann 2012,
Thm. 10). Every edge with an endpoint in $K$ is therefore oriented. At L1, $K = V$, so the
equivalence class is $\{G\}$.

The state of a pair $p = \{a,b\}$ in the class is
$t(p) \in \{\varnothing, a\to b, b \to a, ?\}$, where $?$ means "adjacent, orientation not identifiable".
The class is computed exactly, by enumerating orientations of the true skeleton. Only edges with
both endpoints outside $K$ can be ambiguous; for those, every acyclic orientation is tested against
the condition above for every $I \in \mathcal I$. (v0.1.0 said "enumerate all DAGs for $d\le7$", which is infeasible: there are about $10^9$ DAGs on 7 nodes.)

**Agent claim** per pair: $s(p) \in \{\varnothing, a\to b, b\to a, \leftrightarrow\}$, where $\leftrightarrow$
means both directions were listed.

$$\mathrm{correct}(p) = [t=\varnothing \wedge s=\varnothing] \vee [t\in\{\to,\leftarrow\} \wedge s=t] \vee [t = ? \wedge s \ne \varnothing]$$

* $\mathrm{TP} = \#\{p: t\ne\varnothing,\ \mathrm{correct}\}$
* $\mathrm{FP} = \#\{p: s\ne\varnothing,\ \neg\mathrm{correct}\}$
* $\mathrm{FN} = \#\{p: t\ne\varnothing,\ \neg\mathrm{correct}\}$

So a reversed edge counts as one FP and one FN.

$$\mathrm{F1} = \frac{2\mathrm{TP}}{2\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}\qquad \mathrm{SHD} = \#\{p : \neg\mathrm{correct}(p)\}$$

* Random reference: $\mathbb E[\mathrm{SHD}]$ in closed form, $\sum_p P(\neg\mathrm{correct}(p))$, which per pair is 1/2 for $t=\varnothing$, 3/4 for an oriented $t$, and 1/2 for $t = ?$. $\mathbb E[\mathrm{F1}]$ is estimated from 4,096 draws on the `reference` stream, so it is deterministic.
* Oracle: F1 = 1, SHD = 0.
* Skill uses F1. SHD is reported alongside.
* Missing answer: 0 points (skill −1), per D4. An answer of the empty graph is scored normally.
* Confounded pairs (L2+): a separate F1 over unordered bidirected pairs.
* Unknown names are rejected with `unknown_variable`, and self-loops with `malformed`.

### 7.3 Predict and counterfactual

Normalised absolute error per question: $e_q = \min\!\big(\lvert\hat y - y^\ast\rvert / s_Y,\ 2 r_q\big)$, where $s_Y$ is the observational sd. A missing answer gets $e_q = 2r_q$.

Random reference, with $[\ell, h] = [\mathrm{lo}_Y, \mathrm{hi}_Y]$ and $w = h - \ell$:
$$r_q = \frac{1}{s_Y}\,\mathbb E_{\hat y\sim\mathcal U[\ell,h]}\lvert\hat y - y^\ast\rvert = \frac{1}{s_Y}\begin{cases}\dfrac{(y^\ast-\ell)^2 + (h-y^\ast)^2}{2w} & \ell \le y^\ast \le h\\[1ex] \left\lvert\tfrac{\ell+h}{2} - y^\ast\right\rvert & \text{otherwise}\end{cases}$$

The oracle's error is $o_q = 0$. Per world and type, over the scored questions:
$$\text{skill}_T = 1 - \frac{\sum_q e_q}{\sum_q r_q}.$$
The cap on $e_q$ makes $\text{skill}_T \ge -1$.

### 7.4 Decide

* Regret $\mathrm{reg}_q = \min\big(U^\ast - U(\hat o),\ 2 r_q\big)$, where $U^\ast = \max_{\text{feasible}} U$ and $U$ is in units of $s_Y$.
* A missing answer, or the choice of an infeasible option, gets $\mathrm{reg}_q = 2r_q$ (skill −1, 0 points), per D4.
* Random reference $r_q$ = mean regret over the feasible options. Oracle 0.
* $\text{skill} = 1 - \sum_q \mathrm{reg}_q / \sum_q r_q$, so skill ≥ −1.

### 7.5 Gap rule

A question is **not scored** (`scored = false`) if its gap $r - o$ is below $\gamma$:

| Type | $\gamma$ |
|---|---|
| graph | 0.05 in F1 |
| predict, counterfactual | 0.05 (in $s_Y$ units) |
| decide | 0.10 (in $s_Y$ units) |

In practice the generator redraws a question (up to a fixed number of draws) until it passes the
gap test, rather than rejecting the whole world, so skipped questions do not occur at L1.

### 7.6 Reward and scorecard

$$R = \frac{\sum_T w_T\,\text{points}_T}{\sum_{T \text{ scored}} w_T}$$
The default weights are all 1, and the budget weight is 0. The weights are recorded in every scorecard.

**Budget used** is reported separately and is not part of the reward.

The scorecard goes to the **harness**. Whether the agent sees it is decided by the feedback arm.

<!-- example: Scorecard -->
```json
{
  "type": "scorecard",
  "schema_version": "0.2.0",
  "episode_id": "ep-7f3a91",
  "graph": {"precision": 0.6667, "recall": 1.0, "f1": 0.8, "shd": 1, "random_f1": 0.32, "random_shd": 2.0,
            "confounded_f1": null, "skill": 0.7059, "points": 0.8529},
  "predict": {"n_questions": 4, "n_answered": 4, "n_scored": 4, "mean_error": 0.41, "random_error": 1.62,
              "oracle_error": 0.0, "skill": 0.7469, "points": 0.8735},
  "counterfactual": {"n_questions": 3, "n_answered": 3, "n_scored": 3, "mean_error": 0.9, "random_error": 1.5,
                     "oracle_error": 0.0, "skill": 0.4, "points": 0.7},
  "decide": {"n_questions": 2, "n_answered": 2, "n_scored": 2, "mean_regret": 0.3, "random_regret": 0.9,
             "skill": 0.6667, "points": 0.8333},
  "budget": {"spent": 188.0, "total": 300.0, "fraction": 0.6267, "observe_units": 60, "experiment_units": 63,
             "invalid_actions": 2},
  "reward": 0.8149,
  "reward_weights": {"graph": 1.0, "predict": 1.0, "counterfactual": 1.0, "decide": 1.0},
  "questions": [
    {"question_id": "q1", "question_type": "graph", "answered": true, "scored": true, "error": 1.0, "skill": 0.7059},
    {"question_id": "q2", "question_type": "predict", "answered": true, "scored": true, "error": 0.21, "skill": 0.87}
  ]
}
```

(The `questions` list is truncated.)

---

## 8. Baselines (Part 6)

All baselines act only through the public interface. The oracle alone is additionally given the
world object, and only in `bench`.

| Baseline | Exploration | Answers |
|---|---|---|
| random | Uniformly random valid actions until the budget runs out | The random reference policy of §7.1 (its expected skill is 0 by construction, a test in Part 6) |
| correlational | `observe` only, whole budget | PC algorithm (Fisher-z, α = 0.01) gives a CPDAG; one DAG in the class is chosen by a fixed rule; a linear SEM is fitted by OLS; answers come from §2.2 and §2.3 on the fitted model |
| experimental | For each outcome $Y$ (budget and steps split equally): arms that set every other controllable variable to a randomised lo/hi level, the first two all-lo and all-hi (D19) | OLS of $Y$ on the set values; edge $X\to Y$ if $\lvert t\rvert > 3$; cycles broken at the weakest $\lvert t\rvert$; linear SEM refitted on the chosen graph; answers as above |
| oracle | none | Exact answers from the true model |

Acceptance (Part 6): oracle > experimental > correlational > random on predict, counterfactual and
decide skill, with 95% bootstrap intervals over 1,000 seeds.

**Shortcut baselines** (Part 7 attack audit, `causalworld/bench/attacks.py`; pass rule D20):

* **midpoint:** answer every predict question with the range midpoint.
* **observational mean:** observe, then answer with $Y$'s sample mean.
* **no-change:** answer every counterfactual question with the factual value of $Y$.
* **conditioning:** answer with $E[Y \mid X = x]$ from regression, mistaking seeing for doing (predict); factual $Y$ plus the marginal slope times the change (counterfactual).
* **sort-by-variance, sort-by-$R^2$, sort-by-name, each in both directions:** sortnregress graphs.
* **question hints:** read edges off the exam's own predict and counterfactual questions (targets are descendants 75% of the time), alone or orienting the sortnregress skeleton.
* **cheapest, most expensive, most variables set, first feasible:** fixed rules for decide; **correlation sign:** rank options by marginal regression slopes.
* **exploit:** protocol abuse (early answers, overspending, malformed values, overwriting answers, infeasible options). Each guard is checked by error code in a unit test.

Note that "no-change" and "observational mean" are exactly right on questions about
non-descendants. That is by design, since knowing a variable is unaffected *is* causal knowledge.
This is why at most 25% of questions target non-descendants (§6.2).

---

## 9. Feedback module (Part 9)

### 9.1 Claims

Each scored question with points < 0.75 yields one **claim** $(X, Y, \text{kind}, Z)$:

| Question | Claim |
|---|---|
| graph | Each incorrect pair, ordered by the true direction (or the claimed one if there is no true edge). Kind direct. $Z = K \setminus \{X, Y\}$ |
| predict do($S$) on $Y$ | $X = \arg\max_{X\in S}$ of the controlled effect of $X$ on $Y$ with $S\setminus X$ held fixed. Kind total. $Z = S \setminus \{X\}$ |
| counterfactual do($X$) on $Y$ | Kind total. $Z = \emptyset$ |
| decide | The variable with the largest difference in $U$ between the chosen and the best option. Kind total. $Z = \emptyset$ |

The **important mistake** is the claim with the largest loss (1 − points). Ties go to the earlier exam order.

### 9.2 Classification

A **qualifying contrast** for a claim is two agent batches $b, b'$ such that:

* $X$ is set in both, to different values;
* every $z \in Z$ is set in both, to the same value;
* both set the same variables, all at equal values except $X$, and neither sets $Y$ (D24).

Classification:

1. **never_tested:** no batch sets $X$.
2. **uncontrolled:** $X$ was set, but no qualifying contrast exists.
3. **underpowered:** every qualifying contrast has power < 0.8 at the larger of $\lvert\delta\rvert$ and $\delta_{\min} = 0.5\,s_Y$ (D22). Power is $\Phi(\lvert\delta\rvert/\mathrm{SE} - 1.96) + \Phi(-\lvert\delta\rvert/\mathrm{SE} - 1.96)$, with $\mathrm{SE} = \sqrt{V_b/n_b + V_{b'}/n_{b'}}$ computed from the true interventional variances.
4. **misread:** a well-powered qualifying contrast existed, **and the agent's own data from it pointed to the right answer** (pooled $\lvert t\rvert \ge 2.5$ with the true sign for a true effect, or $\lvert t\rvert < 2.5$ for a true null), but the answer was still wrong.
5. **unresolved:** a well-powered qualifying contrast existed, but its realised estimate was inconclusive or pointed the wrong way, so the error is not a misreading.

If no question has points < 0.75, the result is `none`.

**Credit (D15).** This ladder follows the error attribution of Causal Discovery Bench (Liu et al.
2026, App. G): "never tested, tested without control, underpowered, unresolved at submission, or
resolved and misread". It is charged, as there, to the first step failed. Our differences: claims
come from ground truth per exam question, not from a parent-set answer, and a qualifying contrast
must hold the claim's set $Z$ fixed. Contrasts are pooled by inverse variance, as there.

**Classifier validation** (Part 9): scripted agents that make each planted mistake type are
classified with ≥ 95% accuracy.

### 9.3 Replays (arm E) and placebo (arm F)

**Settling design.** It depends only on the claim kind, never on the true structure, so the
design itself reveals nothing:

* direct: $\mathrm{do}(X = \mathrm{hi}, K\setminus\{X,Y\} = \mathrm{mid})$ versus $\mathrm{do}(X = \mathrm{lo}, \ldots)$;
* total: $\mathrm{do}(X = \mathrm{hi})$ versus $\mathrm{do}(X = \mathrm{lo})$, with $Z$ held at the question's values.

**Rerun** (never_tested, uncontrolled, underpowered, unresolved; D23):

* Take the agent's reference batch(es): its largest batch that set $X$ (uncontrolled), its best contrast (underpowered, unresolved), or its largest batch overall (never_tested). Let $c$ be their total cost.
* Take the first $m = \lfloor c / \text{cost per unit of the design}\rfloor$ unit ids of those batches and split them alternately between the two arms. The same ids mean the same noise. If $m < 4$, use 4 units and log `replay_cost_matched = false`.
* The output is exactly what the environment would return for those unit ids under that design (property test: bit-identical).

**Reanalysis** (misread): a `Comparison` computed from the agent's own best qualifying contrast.

**Placebo (F).** It has the identical format, unit count and cost. The settling variable is
replaced by $W$, drawn on the `feedback` stream from the controllable non-ancestors of $Y$
other than $X$. If there are none, it is an observational rerun of the same units.

**Known confound** (to be reported in the paper). A rerun on the same units is a *paired*
comparison with no unit-to-unit noise, so it is more informative than any experiment the agent
could actually run. F shares this property, so E vs F isolates content. E vs D, however, compares
world-specific paired evidence with generic text.

### 9.4 Arm contents

Every arm ends with a note request. Arms C–F include everything in B. No message names the arm (D6).
The scorecard shown to the agent is the agent-facing copy (D12), with an empty `questions` list.

| Arm | scorecard | diagnosis | procedure | replay |
|---|---|---|---|---|
| A none | – | – | – | – |
| B score | ✓ | – | – | – |
| C diagnosis | ✓ | ✓ | – | – |
| D procedure | ✓ | – | ✓ (fixed text below) | – |
| E replay | ✓ | – | – | ✓ (real) |
| F placebo | ✓ | – | – | ✓ (placebo) |

**Diagnosis template (C):** "Your largest loss was on question {qid} (about {X} and {Y}).
Mistake type: {never tested | tested without control | underpowered | had the evidence but misread it}.
{One fixed sentence per type.}"
It names only the claim's variables. It does reveal that the agent's answer on that pair was
wrong, which is acceptable because training worlds are never reused.

**Procedure text (D)**, identical for every world:

> 1. To learn whether A affects B, set A yourself; co-variation in observed data does not show direction.
> 2. Compare at least two settings of A far apart, with every other variable you set held at the same values in both.
> 3. To tell a direct effect from one that passes through other variables, also hold those other variables fixed. If B still moves with A, the effect is direct.
> 4. Use enough units per setting that the difference in means is large compared with its standard error, about sd·√(2/n).
> 5. Before answering, check each claim against a controlled comparison in your own data.
> 6. A variable that does not change when you set A is not affected by A.

<!-- example: FeedbackMessage -->
```json
{
  "type": "feedback",
  "episode_id": "ep-7f3a91",
  "scorecard": null,
  "diagnosis": null,
  "procedure": null,
  "replay": {
    "kind": "rerun",
    "question_id": "q1",
    "agent_batches": [
      {"batch_id": "b2", "kind": "observe", "do": {}, "n": 8, "cost": 8.0, "units": [
        {"unit_id": "u5", "values": {"X1": 1.31, "X2": 2.9, "X3": 4.4}},
        {"unit_id": "u6", "values": {"X1": -0.52, "X2": 2.2, "X3": 0.71}},
        {"unit_id": "u7", "values": {"X1": 3.07, "X2": 3.4, "X3": 6.02}},
        {"unit_id": "u8", "values": {"X1": 0.11, "X2": 2.6, "X3": 2.95}},
        {"unit_id": "u9", "values": {"X1": 2.48, "X2": 3.1, "X3": 5.37}},
        {"unit_id": "u10", "values": {"X1": -1.9, "X2": 1.8, "X3": -0.44}},
        {"unit_id": "u11", "values": {"X1": 0.86, "X2": 2.5, "X3": 2.71}},
        {"unit_id": "u12", "values": {"X1": 1.77, "X2": 3.0, "X3": 4.03}}
      ]}
    ],
    "replay_batches": [
      {"batch_id": "r1", "kind": "experiment", "do": {"X1": 9.4, "X2": 2.7}, "n": 2, "cost": 4.0, "units": [
        {"unit_id": "u5", "values": {"X1": 9.4, "X2": 2.7, "X3": 4.1}},
        {"unit_id": "u7", "values": {"X1": 9.4, "X2": 2.7, "X3": 5.22}}
      ]},
      {"batch_id": "r2", "kind": "experiment", "do": {"X1": -6.2, "X2": 2.7}, "n": 2, "cost": 4.0, "units": [
        {"unit_id": "u6", "values": {"X1": -6.2, "X2": 2.7, "X3": 1.9}},
        {"unit_id": "u8", "values": {"X1": -6.2, "X2": 2.7, "X3": 3.36}}
      ]}
    ],
    "comparison": null
  },
  "note_request": {"max_words": 300, "max_chars": 2400, "current_note": ""}
}
```

(A real arm-E message also carries the scorecard. It is null here for brevity.)

<!-- example: NoteMessage -->
```json
{"type": "note", "text": "Always set one variable at two far-apart values while holding the others fixed."}
```

<!-- example: FeedbackLogRecord -->
```json
{
  "type": "feedback_log",
  "episode_id": "ep-7f3a91",
  "run_id": "pilot-A-r1",
  "arm": "A",
  "mistake": "uncontrolled",
  "question_id": "q1",
  "replay_cost_matched": null,
  "message": {"type": "feedback", "episode_id": "ep-7f3a91", "scorecard": null, "diagnosis": null,
              "procedure": null, "replay": null,
              "note_request": {"max_words": 300, "max_chars": 2400, "current_note": ""}},
  "note_before": "",
  "note_after": "Hold other variables fixed."
}
```

**Notes.**

* Notes over the limit are truncated at the word limit, and the truncation is logged.
* The note is held by the harness and passed to the agent at each reset. The environment never sees it.

---

## 10. Leak rules (tested in Part 5 by fuzzing, Part 7 by attacks)

1. During an episode, the agent receives only the messages in §5 and §6. None of them contains:
   * parents, weights, noise, seeds, salts or the world key;
   * the topological order, or question truth.
2. `state()` returns the public state only: status plus the agent's own batches.
3. Error messages are templates. Logs written during an episode contain only what the agent saw.
4. Questions exist only after `finish`.
5. Ground truth is written to a harness-only truth record after `DONE` and is never sent to the agent. The scorecard has no truth fields (D12).
6. Replays return only data the public interface could produce for the same unit ids (§9.3).
7. **Fuzz test** (Part 5): random action sequences across 10,000 episodes. Every message is checked against a deny-list of hidden values (all weights, $c$, $\sigma$, $\mu$ and $\tau$, matched at 6 significant figures, excluding values the agent itself sent). Values whose 6-s.f. form has fewer than 3 significant digits (a weight of 1.0000045 prints as "1") are left out and counted, since they cannot be told apart from protocol integers.

---

## 11. Agent interface (Part 8)

An agent implements `act(observation: dict) -> dict` over the JSON messages above. JSON Schemas
for all messages are exported from the pydantic models, so non-Python agents can validate their
own messages. Server and MCP adapters (Part 11) wrap the same engine.

---

## 12. Study protocol and pre-registered pilot analysis

### 12.1 Fixed before any run

* **Primary contrast (D14):** arm E vs arm D, on test worlds from the collider and mediator families (D7), with feedback off and the note frozen. This is the only primary contrast.
* **Pre-registered validity check:** $D_E - D_F$. If E does not beat its matched placebo, an E–D difference cannot be attributed to the evidence the replay shows.
* **Outcome** per (arm $a$, run $r$, test world $w$):
  $$\Delta_{arw} = S(\text{note}_{ar}, w) - S(\varnothing, w),$$
  where $S$ is the mean clipped skill over the four question types. Same model, settings and exam.
* **Arm effect:** $D_a = \overline{\Delta}_{a\cdot\cdot}$. Primary estimand: $D_E - D_D$.
* **Secondary outcomes:**
  * each type's skill;
  * **controlled share**: among the agent's experiment batches, the fraction that form a contrast with another batch having the same target set and differing in exactly one value. It is reported for target sets of size ≥ 1 and of size ≥ 2;
  * cost (tokens, USD);
  * all other arm contrasts, including those against F, B and A.
* **Reported per test family (D25):** $D_a$ and each type's skill for collider and mediator separately, as well as pooled. Decide skill is reported but not read as causal skill (Part 7 failure).
* **Shortcut diagnostics (D25), per arm, with and without the note:**
  * agreement of the agent's graph answers with the descending-$R^2$ sortnregress graph (share of claimed edges that it also claims), since a note learned on forks could encode "the best-predicted variable is the cause";
  * the exam-hint floor: the graph skill of `graph_question` and `graph_question_skeleton` on the same test worlds, beside the agent's.

### 12.2 Pilot (Part 10)

* One model.
* Arms A, B, D, E, F.
* 3 runs per arm.
* Training worlds: chain and fork families, 10 per run. Test: 50 fixed collider and mediator worlds, shared across all arms and runs (D26).
* Runner `causalworld/bench/pilot.py`; analysis `causalworld/bench/pilot_analysis.py` (from raw logs only); cost estimate `causalworld/bench/cost.py`.

The pilot **estimates**. It does not test the hypothesis. It reports:

* $D_a$ with run-level t-intervals ($\mathrm{df} = 2$ per arm);
* the crossed variance components (run, world, run × world) from method-of-moments estimators;
* Hedges' $g$ at the run level.

**Power analysis.** Simulate the crossed model with the estimated components for
runs ∈ {3, 5, 8, 12} and worlds ∈ {50, 100, 200}, α = 0.05 two-sided, at the smallest effect of
interest $\delta = 0.10$ composite skill and at the observed effect.

**Then STOP**, and we decide together whether to continue, change the design or publish a negative result.

### 12.3 Full study

Section 8 of the brief, unchanged:

* ≥ 3 runs per arm (more if the power analysis says so);
* 3 agent designs × 3 models;
* report every arm, with intervals, effect sizes and cost.

---

## 13. Dependencies and engineering

* **Runtime:** numpy, pydantic v2, networkx, as in the brief.
* **Development:** pytest, hypothesis (property tests across seeds), ruff (lint and format), mypy (types).
* **Planned additions, to be justified when added:** OpenEnv and its server stack (Part 11), an MCP SDK (Part 11), model SDKs (Part 8, adapters only).
* **Import rule:** `core`, `episode` and `feedback` import only the standard library, numpy, pydantic and networkx (enforced by `tests/test_import_boundaries.py`).
* **Python:** 3.11+. CI runs 3.11, 3.12 and 3.13 on Linux and Windows.

---

## Change log

| Version | Date | Change | Approved |
|---|---|---|---|
| 0.1.0 | 2026-12-12 | First approved version (D1–D13) | owner, 2026-12-12 |
| 0.2.0 | 2026-12-12 | D14–D18 from the related-work review; fifth mistake type `unresolved`; exact identifiability computation fixed (§7.2); shape-family sampling made explicit (§2.4); schema version 0.2.0 | autonomous, under the owner's standing instruction |
| 0.3.0 | 2026-12-14 | D19 experimental baseline redesign; D20 pre-registered Part 7 pass rule; D21 uninformed floor; §2.7 $R^2$-sortability is structural and sort attacks are judged against `correlational`; §3.1 `version` is the world version; §7.5 questions are redrawn, not worlds rejected; §8 attack list | autonomous, under the owner's standing instruction |
| 0.4.0 | 2026-12-14 | D22 δ_min; D23 unresolved replay; D24 qualifying contrast; D25 Part 7 decide failure published and pilot diagnostics pre-registered (§12.1); D21 floors from 1,000 seeds; §10 deny-list short-number rule | autonomous, under the owner's standing instruction |
| 0.4.1 | 2026-12-14 | D26 pilot details; D27 misread placebo format; D25 wording | autonomous, under the owner's standing instruction |
