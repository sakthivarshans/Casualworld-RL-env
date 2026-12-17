"""Part 10: the pilot pipeline runs end to end for free, and its analysis is correct."""

from pathlib import Path

import numpy as np
import pytest

from causalworld.bench.evaluate import read_jsonl
from causalworld.bench.pilot import (
    PILOT_ARMS,
    controlled_share,
    held_out_worlds,
    main,
    train_worlds,
)
from causalworld.bench.pilot_analysis import (
    analyse,
    simulate_power,
    t_quantile_975,
    variance_components,
    welch,
)
from causalworld.episode.engine import CausalWorldEnv


def test_dry_pilot_runs_end_to_end(tmp_path: Path) -> None:
    out = tmp_path / "dry"
    summary = main(["--dry-run", "--runs", "2", "--train", "2", "--test", "4", "--out", str(out)])
    assert summary["usd_metered"] == 0.0
    test = read_jsonl(out / "test.jsonl")
    assert len(test) == len(PILOT_ARMS) * 2 * 4
    assert len(read_jsonl(out / "baseline.jsonl")) == 2 * 4
    fb = read_jsonl(out / "feedback.jsonl")
    assert len(fb) == len(PILOT_ARMS) * 2 * 2
    assert {r["arm"] for r in fb} == set(PILOT_ARMS)
    notes = read_jsonl(out / "notes.jsonl")
    assert all(n["note"].startswith("Dry-run note") for n in notes)
    assert len(read_jsonl(out / "floors.jsonl")) == 4
    result = analyse(out)
    assert set(result["pooled"]["composite"]["D"]) == set(PILOT_ARMS)
    assert "E-D" in result["pooled"]["composite"]["contrasts"]
    assert {"collider", "mediator"} <= set(result)


def test_paid_run_needs_explicit_approval() -> None:
    with pytest.raises(SystemExit, match="approve-usd"):
        main(["--model", "claude-opus-5-5"])


def test_train_and_test_worlds_are_disjoint_and_fixed() -> None:
    train = {s for r in range(3) for s, _ in train_worlds(r, 10)}
    test = {s for s, _ in held_out_worlds(50)}
    assert not train & test
    assert {f for _, f in train_worlds(0, 10)} == {"chain", "fork"}
    assert {f for _, f in held_out_worlds(50)} == {"collider", "mediator"}
    assert train_worlds(1, 10) == train_worlds(1, 10)


def test_controlled_share() -> None:
    env = CausalWorldEnv()
    env.reset(seed=0)
    names = [env.world.names[t] for t in env.world.display_order]
    lo = {n: float(env.world.lo[env.world.index(n)]) for n in names}
    hi = {n: float(env.world.hi[env.world.index(n)]) for n in names}
    a, b = names[0], names[1]
    for do in (
        {a: lo[a], b: lo[b]},
        {a: hi[a], b: lo[b]},  # pairs with the first: differs only in a
        {a: hi[a]},  # no partner with the same target set
    ):
        env.step({"type": "experiment", "do": do, "n": 2})
    env.step({"type": "observe", "n": 2})
    share = controlled_share(env._batches)
    assert share["controlled_share"] == pytest.approx(2 / 3)
    assert share["controlled_share_multi"] == pytest.approx(1.0)


def test_t_quantiles() -> None:
    assert t_quantile_975(2) == pytest.approx(4.303)
    assert t_quantile_975(10) == pytest.approx(2.228)
    assert t_quantile_975(120) == pytest.approx(1.980, abs=2e-3)


def test_variance_components_recover_simulated_values() -> None:
    rng = np.random.default_rng(1)
    runs, worlds = 40, 200
    r = rng.normal(0, 0.2, runs)
    w = rng.normal(0, 0.3, worlds)
    y = 0.1 + r[:, None] + w[None, :] + rng.normal(0, 0.5, (runs, worlds))
    d = {i: {j: float(y[i, j]) for j in range(worlds)} for i in range(runs)}
    comp = variance_components(d)
    assert comp is not None
    assert comp["run"] == pytest.approx(0.04, rel=0.5)
    assert comp["world"] == pytest.approx(0.09, rel=0.3)
    assert comp["residual"] == pytest.approx(0.25, rel=0.1)


def test_power_grows_with_runs_and_is_near_alpha_without_effect() -> None:
    comp = {"run": 0.01, "world": 0.05, "residual": 0.2}
    p3 = simulate_power(comp, 0.1, 3, 50, reps=600)
    p12 = simulate_power(comp, 0.1, 12, 50, reps=600)
    assert p12 > p3
    null = simulate_power(comp, 0.0, 5, 50, reps=1500)
    assert null < 0.09


def test_welch_hedges_sign() -> None:
    res = welch(np.array([0.3, 0.4, 0.35]), np.array([0.1, 0.15, 0.05]))
    assert res["difference"] == pytest.approx(0.25)
    assert res["ci95"][0] > 0
    assert res["hedges_g"] > 0

def test_pilot_config_defaults_match_spec() -> None:
    from causalworld.bench.pilot import PilotConfig
    cfg = PilotConfig()
    assert len(cfg.arms) == 5
    assert cfg.runs == 3
    assert cfg.train_worlds == 10
    assert cfg.test_worlds == 50

def test_cost_estimate_contains_all_models() -> None:
    import json
    from pathlib import Path
    p = Path("results/part10_cost_estimate.json")
    if not p.exists():
        import pytest; pytest.skip("cost estimate not generated yet")
    d = json.loads(p.read_text(encoding="utf-8"))
    assert "claude-opus-5-5" in d["pilot"]["usd_total_range"]
    assert "claude-haiku-5-5" in d["pilot"]["usd_total_range"]

def test_train_and_held_out_worlds_never_overlap_across_runs() -> None:
    from causalworld.bench.pilot import train_worlds, held_out_worlds
    test_seeds = {s for s, _ in held_out_worlds(200)}
    for run in range(5):
        train_seeds = {s for s, _ in train_worlds(run, 50)}
        assert not (train_seeds & test_seeds), f"overlap in run {run}"

def test_part9_validation_all_rows_above_95_percent() -> None:
    from pathlib import Path
    p = Path("results/part9_classifier_validation.txt")
    if not p.exists():
        import pytest; pytest.skip("validation file not present")
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("kind"): continue
        parts = line.split(", ")
        if len(parts) < 3: continue
        num, den = map(int, parts[2].split("/"))
        rate = num / den if den else 1.0
        assert rate >= 0.95, f"Row below 95%: {line}"
