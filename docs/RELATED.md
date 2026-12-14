# Related work (Part 2)

Review date: 2026-12-12. The field moves fast: six of the closest papers below appeared between
September and November 2026. This review should be repeated before any submission.

**How the sources were read.** Papers were read from their arXiv HTML pages. Long pages were often
returned only partly verbatim; the rest came as a machine summary. The **Read** column says what
was actually seen. Numbers attributed to a paper are its own claims and were not reproduced here.

---

## 1. Bottom line

**The research question has not been answered.** I found no work that:

1. shows an agent, **in context after an episode**, a rerun of *its own units* under the experiment that would have settled its mistake; or
2. compares feedback formats (score, diagnosis, written procedure, replay, placebo replay) on whether a causal-experimentation skill **transfers to unseen graph shapes** after feedback is switched off.

**But much of the surrounding design is already published:**

* The mistake taxonomy (never tested / uncontrolled / underpowered / misread) is essentially identical to Causal Discovery Bench's error-attribution ladder.
* "A written procedure makes agents run controlled experiments" is already shown there, within a single episode: *"The behavior is installable; the capability is not."*
* Replaying from a restored state with coupled random draws exists (PCCC-RL), but only as a training signal for credit assignment, never shown to the agent.
* Placebo-feedback controls for agents exist (PermuLoop).
* Cross-episode reflective notes exist (ERL, HExA, CauProphet), but not for causal experimentation with structural transfer.

So the contribution must be stated narrowly. §5 proposes the sharpened question.

---

## 2. Comparison table

Legend: ✓ yes · ✗ no · ~ partly · ? not established from what was read.

| Work | World | Multi-variable interventions (hold others fixed) | What is scored | Learning across episodes | Feedback formats compared | Transfer to unseen structures | Replay / counterfactual feedback to agent | Code | Read |
|---|---|---|---|---|---|---|---|---|---|
| [CausaLab](https://arxiv.org/abs/2605.26029) (Yang, Zhang et al., May 2026) | Random SCM, 3–7 nodes, linear + quadratic; shift interventions; hidden disturbance, not latent confounders | ✗ one property per step | Held-out prediction + graph and equation recovery through a hypothesis DSL | ✗ (within-episode notes only) | ✗ (verification step tested) | ✗ | ✗ | [GitHub](https://github.com/DylanZSZ/CausaLab) (a second URL on the project page) | HTML §1–8 + App. A.1–A.8 verbatim; A.9+ summary |
| [ACDB](https://arxiv.org/abs/2609.31675) (Deb, Shah, Krishnan, Sep 2026) | Linear-Gaussian, d = 4–7, no latents, names permuted | ✗ single-node do | Skeleton F1, CPDAG-compelled F1, directed F1/SHD, intervention efficiency; random-DAG floor | ✗ | ✗ (stats-tool access) | ✗ | ✗ | none found | HTML ~80% verbatim |
| [CausalGame](https://arxiv.org/abs/2607.04293) (Chen et al., ICML 2026 oral) | Drone-design game over a hidden SCM; selection bias, measurement noise, confounders; misleading priors by design | ~ full design vectors | Survival rate + LLM-judge rubric | ✗ | ✗ | ~ distribution-shift variant | ✗ | [GitHub](https://github.com/viewsetting/CausalGame) (site also links a second org) | HTML first ~25% verbatim, rest summary; site read |
| [Causal Discovery Bench](https://arxiv.org/abs/2611.09934) (Liu, Peng, Shen, Gao, Nov 2026) | Linear + nonlinear SEM, outcome Y and p candidates, no latents, random names | ✓ do on a set S | Parent set of Y, per-unit effects / dose-response; 40 measures incl. **error attribution** | ✗ | ~ budget, cap, tools, **written procedure**, objective prompts, *within* episode | ✗ (chain/star/fork/collider/diamond are evaluated, not used as a transfer split) | ✗ | [GitHub](https://github.com/mshen1019/causal-discovery-bench) | Full PDF text extracted (20 pp.); read §1–2, §5.3, App. B, G, I, J.1 |
| [ACED-Bench](https://arxiv.org/abs/2610.14381) (Chen et al., Oct 2026) | Continuous SCMs (Repair) and categorical PGMs (Query); hidden subtypes and competing causes | ✓ | Fix rate, ancestry queries, constrained decisions | ✗ (within-episode notes vs full history) | ✗ | ✗ (held-out worlds only) | ✗ | [GitHub](https://github.com/Rose-STL-Lab/ACED-Bench) | HTML two chunks verbatim; appendices D–F not read |
| [HExA](https://arxiv.org/abs/2606.29315) (Chandra et al., UMass, Jun 2026) | Interphyre (2D physics), reasoning puzzles, games, DiscoverPhysics; **no SCM** | n/a | Task success | ✓ skill + mistake bank, distilled by an evolver that contrasts high- vs low-reward trajectories | ~ no feedback / binary / full simulator; **length-matched bank from another level** as a placebo | ✓ easier → harder levels, cross-task | ✗ Interphyre has snapshot/restore **counterfactual branching** (App. C.4.1), but it serves interpretability (pairing activations with counterfactual outcomes). The actor sees only distilled skills and mistake records, never rerun evidence | GitHub (named in summary, unverified) | Full PDF text extracted (144 pp.); searched for counterfactual/branch/replay/evolver; read §3 and App. C.4 passages |
| [ERL (reflective)](https://arxiv.org/abs/2603.24639) (Allard et al., Mar 2026) | Gaia2, τ²-bench tool use; no causal task | n/a | Success rate | ✓ heuristic pool | ~ heuristics vs raw trajectories; success vs failure heuristics | ~ held-out universes, same tools | ✗ | ? | HTML verbatim |
| [ERL (reinforcement)](https://arxiv.org/abs/2602.13949) (Shi et al., Feb 2026) | FrozenLake, Sokoban, HotpotQA | n/a | Reward | ✓ reflection memory + weight updates | ~ RLVR vs reflection vs no-memory | ~ held-out instances, same generator | ✗ | ? | HTML verbatim to App. B.3 |
| [CausalWorld](https://arxiv.org/abs/2010.04296) (Ahmed et al., 2020; ICLR 2021) | TriFinger robot simulation; do-interventions on physical factors (mass, friction, colour…) | n/a | Block-stacking reward | ✓ RL training | ✗ | ✓ train/eval spaces A/B | ✗ | project site failed (certificate error) | ar5iv ~70% verbatim |
| [PCCC-RL, calibrated counterfactual replay](https://arxiv.org/abs/2606.05263) (Meng et al., ACML 2026) | Multi-hop QA evidence seeking | n/a | Exact match + support | ✓ PPO weights | ~ AM-CF, IM-CF, **shuffled-pairs placebo** | ~ secondary environments | **Training signal only**: restore state, branch, coupled random draws | none found | HTML partly verbatim |
| [Counterfactual Distillation](https://arxiv.org/abs/2603.16843) (Ge et al., NeurIPS 2026) | WebShop, ALFWorld, ScienceWorld, Sokoban, code | n/a | Pass@k | ✓ SFT on revised actions | ~ vs ACE playbook (procedure-like) | ~ MBPP only | Branch replay, used for training; reflection removed at test | [GitHub](https://github.com/motigrez/Counterfactual-Distillation) | HTML partly verbatim |
| [CausalFlow](https://arxiv.org/abs/2605.25338) (Bonagiri et al., May 2026) | GSM8K, MBPP, search QA | n/a | Repair rate | ✗ | ~ vs Self-Refine / Self-Reflection | ✗ | Step-level counterfactual repair of logged traces; uses gold answers | anonymous link | HTML partly verbatim |
| [CauProphet](https://arxiv.org/abs/2610.32477) (Wu, Lu, Oct 2026) | Finance factor search, forecasting, BLADE, AppWorld, CausalGame, three small SCMs | ? | Domain metrics; SCM effect error | ✓ persistent "causal cognition" memory | ✗ (vs text memory only) | ✗ (forward in time, not unseen graphs) | ✗ | [GitHub](https://github.com/OpenCausaLab/CauProphet) | HTML two chunks verbatim |
| [RAUMA](https://neurips.cc/virtual/2026/156578) (Ha M Hieu, NeurIPS 2026 workshop) | Active orientation under a small budget | ? | Directed F1 | ✗ | ✗ | ? | ✗ | none | **Abstract only**; [OpenReview](https://openreview.net/forum?id=68SUWs0GJE) not opened |
| [PermuLoop](https://neurips.cc/virtual/2026/172637) (Swain et al., NeurIPS 2026 workshop) | CRISPR gene-discovery screens | n/a | Hit rate | ✓ in-context rounds | ✓ **true vs permuted vs no feedback**, round-1 placebo | ✗ | ✗ | none | **Abstract only**; [OpenReview](https://openreview.net/forum?id=EopwVp2E1m) not opened |
| [Grounding Before Generalizing](https://arxiv.org/abs/2604.24062) (Xiang et al., CogSci 2026) | OpenLock levers | n/a | Attempts to solve | ✓ across trials | ✗ | ✓ CC↔CE structure transfer | ✗ | ? | Search snippets only (**not opened**) |
| [BoxingGym](https://arxiv.org/abs/2501.01540) (Gandhi et al., NeurIPS 2025) | 10 domain-grounded generative models | ~ | EIG of designs, explanation-based prediction | ✗ | ✗ | ✗ | ✗ | [GitHub](https://github.com/kanishkg/boxing-gym) | Search snippets only (**not opened**) |
| [Causal reasoning from meta-RL](https://arxiv.org/abs/1901.08162) (Dasgupta et al., 2019) | Small Gaussian DAGs | ✗ | Interventional + **unit counterfactual** choices | ✓ meta-RL weights | ✗ | ✓ held-out graphs | ✗ | ? | Search snippets only (**not opened**) |
| [CausalArena](https://arxiv.org/abs/2609.11897)? (Sep 2026) | From snippets: a benchmark of causal-discovery *methods*, not agents. **Uncertain** whether this is the "CausalArena" that Causal Discovery Bench App. I lists among concurrent agent benchmarks; that reference was not found in the extracted reference list | n/a | Method rankings | n/a | n/a | n/a | n/a | ? | Search snippets only (**not opened**) |
| [CrashGym](https://arxiv.org/abs/2610.29245) (Lu et al., Oct 2026) | Replayable market simulator; lab experiments before a decision | ~ | Regret (with a placebo-tools arm) | ✗ | ~ observe-only vs placebo tools vs lab | ~ new worlds, same construction | ✗ (replays only for score verification) | not released | HTML ~55% verbatim |

**Human learning.** [Chen & Klahr 1999](https://www.cmu.edu/dietrich/psychology/pdf/klahr/PDFs/chen-klahr.pdf)
and [Klahr & Nigam 2004](https://www.cmu.edu/dietrich/psychology/pdf/klahr/PDFs/KlahrNigam.PsychSci.pdf)
found that explicit instruction in the control-of-variables strategy (CVS) transfers to new
domains better than discovery alone. This is the human version of our D-vs-E question, and it is
a prior against replay beating a procedure. Both were seen in search snippets only (**not opened**).

**Known background, cited from memory and not opened in this review:** Reflexion (Shinn et al.
2023), ExpeL (Zhao et al. 2024), Lampinen et al. 2022 (learning from explanations in context),
Kosoy et al. 2022 (causal overhypotheses), Hauser & Bühlmann 2012 (interventional equivalence),
Reisach et al. 2021 (varsortability).

---

## 3. What is not new

| Element of our plan | Already done by |
|---|---|
| Interactive hidden-SCM environment for LLM agents, with a budget | CausaLab, ACDB, Causal Discovery Bench, ACED-Bench, CausalGame |
| Multi-variable do to hold variables fixed; controlled-experiment counts as a metric | Causal Discovery Bench (controlled experiments per episode is its headline measure), ACED-Bench |
| **Mistake taxonomy:** never tested / without control / underpowered / misread | **Causal Discovery Bench, Appendix G**: never tested, tested without control, underpowered, unresolved at submission, resolved and misread, charged to the first step failed. Ours is a near copy and must be credited as such |
| A **written procedure** raises controlled experimentation | Causal Discovery Bench §5.3 and App. J (moves models from 0 to 2.7–4.5 controlled experiments; accuracy gap remains) |
| Decision-quality questions (regret) | ACED-Bench, CrashGym |
| Graph scoring that respects identifiability | ACDB (CPDAG ceiling), CausaLab (IMEC) |
| Mixing prediction and structure scores, and showing they diverge | CausaLab |
| Misleading semantic priors | CausalGame (designed-to-mislead themes) |
| Random names and permuted order to block semantic and order shortcuts | ACDB, Causal Discovery Bench |
| Cross-episode notes or skill banks that improve agents | ERL, HExA, ExpeL/Reflexion, CauProphet |
| Counterfactual branch replay from a restored state with coupled randomness | PCCC-RL (training signal), Counterfactual Distillation (training signal) |
| Placebo or permuted feedback as the control for "learns from feedback" | PermuLoop, PCCC-RL (shuffled pairs), CrashGym (placebo tools) |
| Unit-level counterfactual questions in a causal task | Dasgupta et al. 2019 (meta-RL, not LLMs) |
| A Gym-style or plug-in causal environment | CausalPlayground (Gymnasium; seen in search only), CausaLab |

---

## 4. What appears new

Each claim below means "not found in this review", not "proven absent".

1. **Counterfactual experiment replay as in-context feedback.** The agent is shown its own units rerun under the settling experiment, at equal cost, beside its own result. The closest work (PCCC-RL, Counterfactual Distillation) uses branch replay only to compute training credit and never shows the evidence to the agent.
2. **A controlled comparison of feedback formats for causal experimentation:**
   * the arms: none / score / diagnosis / procedure / replay / matched placebo replay;
   * measured after feedback is switched off and the note frozen;
   * with paired evaluation on identical test worlds, and runs as a unit of variance.

   Causal Discovery Bench tests the procedure only as an always-on prompt, within an episode.
3. **Learning across episodes in causal discovery, with a structural transfer split:** train on graphs where no node has two parents, test on collider and mediator families (D7). No causal benchmark found trains on some graph families and tests on others.
4. **Combining four question types in one exam** (graph, interventional prediction, unit counterfactual, decision), with per-world normalisation against random and oracle. Each type exists somewhere. The combination, and the skill normalisation, were not found. This is a minor engineering point, not a research claim.

**Not novel enough to claim:** the OpenEnv and MCP packaging, the skins, and the scoring maths.
These are engineering.

---

## 5. What is uncertain, and the sharpened research question

### Uncertain

* **Partial reading.** RAUMA and PermuLoop were read only as abstracts, and the appendices of several papers were not read verbatim. A paper in that unread material could contain an in-context replay arm. HExA, the most likely candidate, was checked in full text (see its row): its counterfactual branching is not shown to the agent.
* **OpenReview and workshop papers** from NeurIPS 2026 (December 2026) were found only through abstracts. Workshops on AI scientists, held this month, are the most likely place for a scoop.
* **Unpublished concurrent work.** Four close papers appeared in October–November 2026 alone.
* **The prior from Causal Discovery Bench and RAUMA works against us.** Both suggest the bottleneck is turning evidence into a conclusion ("misread"; LLMs "decide at chance" from two means), not collecting evidence. A replay mainly shows better *evidence*. It may then help less than expected, except through its "reanalysis" branch.
* **The prior from Chen & Klahr also works against us.** In humans, explicit procedure instruction transfers well.

### Is the original question still worth asking?

Yes, but stated narrowly. Causal Discovery Bench already shows that a procedure installs the
*behaviour* but not the *capability* within an episode. The open question is whether
evidence-based feedback during training closes that gap *after* the feedback is removed.

**Proposed primary question (replaces brief §2):**

> After training with feedback, with feedback then switched off and the note frozen, does an LLM
> agent trained with **counterfactual experiment replay** (arm E) achieve higher causal skill on
> **unseen collider and mediator graphs** than one trained with a **written procedure** (arm D)?

The single primary contrast is $D_E - D_D$ (SPEC §12.1).

**Pre-registered validity check:** $D_E - D_F$, replay content vs replay format. If E does not
beat F, any E-vs-D difference cannot be attributed to the evidence the replay shows.

**Pre-registered secondary questions:**

* Does E raise the controlled-experiment share above D? Causal Discovery Bench predicts that D already raises it.
* Does E reduce misread errors more than D? This targets the bottleneck Causal Discovery Bench and RAUMA identify.

---

## 6. Changes to SPEC.md this implies (proposed, not yet made)

1. **Credit and align the taxonomy (§9.2).** Adopt Causal Discovery Bench's fifth level, "unresolved at submission". State that the ladder follows their Appendix G, with our differences: ground-truth claims per question, and contrasts that require held-fixed sets.
2. **Arm D wording (§9.4).** Consider using a procedure equivalent to their published strategy module S1 (App. J.1), adapted to our interface. Arm D would then replicate their condition, which makes our E-vs-D result comparable to theirs.
3. **Baselines (§8).** Add two published references:
   * the Causal Discovery Bench "reference statistician": screen, one powered controlled contrast per candidate, Welch t-test, Bonferroni;
   * the ACDB "PC + greedy active" heuristic.
4. **Placebo logic.** PermuLoop shows that apparent learning from feedback can be mostly generic. Keep arm F, and consider a permuted-score variant of arm B as a cheap extra control.
5. **Rename.** "CausalWorld" is taken (Ahmed et al. 2020). CausaLab, Causal Lab, CausalArena, CausalGame and CausalPlayground are also in use. Choose a distinct name before release. Whether `causal_world` is the existing project's package name was **not verified**.

---

## 7. Search log

**Searches** (standard unless marked):
* the seven named works;
* "counterfactual experiment replay feedback LLM agent … transfer" (extended);
* "better experiment would have shown … written instructions" (extended);
* "LLM agents learn causal discovery skill from feedback memory … unseen graphs" (extended);
* "contrastive evidence … placebo" (extended);
* ACED-Bench, BoxingGym, CausalArena, PermuLoop / permuted feedback, Chen & Klahr, OpenLock transfer, Dasgupta 2019, OpenEnv causal environments.

**Could not open:**
* the CausalWorld project site (certificate error);
* the RAUMA and PermuLoop full papers (OpenReview, not fetched);
* the GitHub repositories (none fetched);
* Grounding Before Generalizing, BoxingGym, Dasgupta 2019, CausalArena and Chen & Klahr (search snippets only).

## What is genuinely new

Counterfactual Experiment Replay (arm E) has not been evaluated as a feedback mechanism in prior work. The question of whether showing an agent what a better experiment would have revealed on its own noise realisation transfers as a causal skill is unanswered.
