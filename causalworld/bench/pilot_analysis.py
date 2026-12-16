# Primary metric: skill with note minus skill without (SPEC 12.1, D26)
"""Pre-registered pilot analysis (SPEC section 12), from the raw logs of ``pilot.py`` only.

Outcome: Delta_arw = S(note_ar, w) - S(empty, w), where S(empty, w) is the mean over the
no-note baseline episodes of world w. The unit of replication is the run: arms are compared on
run means with Welch t intervals, and Hedges' g is computed from run means.

Variance components come from a two-way crossed layout (runs x worlds, one episode per cell)
for each arm, by method of moments, and are averaged over arms. Power is simulated for the
primary contrast with world effects shared between arms (the test worlds are shared), so they
cancel in the contrast; run effects and residuals do not.

    python -m causalworld.bench.pilot_analysis results/pilot
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from causalworld.bench.evaluate import read_jsonl

METRICS = ("composite", "graph", "predict", "counterfactual", "decide")
PRIMARY = ("E", "D")
VALIDITY = ("E", "F")
SMALLEST_EFFECT = 0.10
POWER_RUNS = (3, 5, 8, 12)
POWER_WORLDS = (50, 100, 200)


T975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip
"""Two-sided 95% Student t quantiles for df = 1..30 (standard table)."""


def t_quantile_975(df: float) -> float:
    """Exact table up to df 30 (linear in df between integers, for Welch df); beyond 30, Hill's
    expansion, which is accurate to 3 decimals there."""
    if math.isinf(df) or df > 30:
        z = 1.959963984540054
        if math.isinf(df):
            return z
        g1 = (z**3 + z) / 4
        g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
        return z + g1 / df + g2 / df**2
    df = max(df, 1.0)
    lo = math.floor(df)
    if lo >= 30:
        return T975[29]
    frac = df - lo
    return T975[lo - 1] + frac * (T975[lo] - T975[lo - 1])


def deltas(
    test: list[dict[str, Any]], base: list[dict[str, Any]], metric: str
) -> dict[str, dict[int, dict[int, float]]]:
    """arm -> run -> seed -> Delta."""
    b: dict[int, list[float]] = defaultdict(list)
    for r in base:
        if r[metric] is not None:
            b[r["seed"]].append(float(r[metric]))
    s0 = {s: float(np.mean(v)) for s, v in b.items()}
    out: dict[str, dict[int, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in test:
        if r[metric] is not None and r["seed"] in s0:
            out[r["arm"]][r["run"]][r["seed"]] = float(r[metric]) - s0[r["seed"]]
    return out


def run_means(d: dict[int, dict[int, float]]) -> np.ndarray:
    return np.array([np.mean(list(v.values())) for _, v in sorted(d.items()) if v])


def mean_ci(x: np.ndarray) -> dict[str, Any]:
    n = len(x)
    m = float(x.mean()) if n else float("nan")
    if n < 2:
        return {"mean": m, "ci95": None, "n_runs": n}
    h = t_quantile_975(n - 1) * float(x.std(ddof=1)) / math.sqrt(n)
    return {"mean": m, "ci95": [m - h, m + h], "n_runs": n}


def welch(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = float(a.mean() - b.mean())
    if len(a) < 2 or len(b) < 2:
        return {"difference": diff, "ci95": None, "hedges_g": None}
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / ((va**2) / (len(a) - 1) + (vb**2) / (len(b) - 1)) if se > 0 else math.inf
    h = t_quantile_975(df) * se
    pooled = math.sqrt(
        ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    )
    j = 1 - 3 / (4 * (len(a) + len(b)) - 9)
    g = j * diff / pooled if pooled > 0 else None
    return {"difference": diff, "ci95": [diff - h, diff + h], "df": df, "hedges_g": g}


def variance_components(d: dict[int, dict[int, float]]) -> dict[str, float] | None:
    """Method-of-moments components of a runs x worlds table (complete cells only)."""
    runs = sorted(d)
    worlds = sorted(set.intersection(*(set(d[r]) for r in runs))) if runs else []
    if len(runs) < 2 or len(worlds) < 2:
        return None
    y = np.array([[d[r][w] for w in worlds] for r in runs])
    n_runs, n_worlds = y.shape
    grand = y.mean()
    ms_run = n_worlds * ((y.mean(axis=1) - grand) ** 2).sum() / (n_runs - 1)
    ms_world = n_runs * ((y.mean(axis=0) - grand) ** 2).sum() / (n_worlds - 1)
    resid = y - y.mean(axis=1, keepdims=True) - y.mean(axis=0, keepdims=True) + grand
    ms_res = (resid**2).sum() / ((n_runs - 1) * (n_worlds - 1))
    return {
        "run": max(0.0, float((ms_run - ms_res) / n_worlds)),
        "world": max(0.0, float((ms_world - ms_res) / n_runs)),
        "residual": float(ms_res),
    }


def simulate_power(
    comp: dict[str, float], effect: float, runs: int, worlds: int, reps: int = 2000, seed: int = 0
) -> float:
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        w = rng.normal(0, math.sqrt(comp["world"]), worlds)
        means = []
        for d in (effect, 0.0):
            r = rng.normal(0, math.sqrt(comp["run"]), runs)
            e = rng.normal(0, math.sqrt(comp["residual"]), (runs, worlds))
            means.append((d + r[:, None] + w[None, :] + e).mean(axis=1))
        res = welch(means[0], means[1])
        lo, hi = res["ci95"]
        hits += lo > 0 or hi < 0
    return hits / reps


def analyse(folder: Path) -> dict[str, Any]:
    test = read_jsonl(folder / "test.jsonl")
    base = read_jsonl(folder / "baseline.jsonl")
    out: dict[str, Any] = {"n_test_episodes": len(test), "n_baseline_episodes": len(base)}
    families = sorted({r["family"] for r in test})
    for scope in ["pooled", *families]:
        rows = test if scope == "pooled" else [r for r in test if r["family"] == scope]
        brows = base if scope == "pooled" else [r for r in base if r["family"] == scope]
        block: dict[str, Any] = {}
        for metric in METRICS:
            d = deltas(rows, brows, metric)
            arms = {a: run_means(v) for a, v in sorted(d.items())}
            block[metric] = {
                "D": {a: mean_ci(x) for a, x in arms.items()},
                "contrasts": {
                    f"{a}-{b}": welch(arms[a], arms[b])
                    for a, b in [PRIMARY, VALIDITY, ("E", "B"), ("D", "B"), ("B", "A"), ("E", "A")]
                    if a in arms and b in arms
                },
            }
        out[scope] = block
    d = deltas(test, base, "composite")
    comps = [c for c in (variance_components(v) for v in d.values()) if c]
    if comps:
        comp = {k: float(np.mean([c[k] for c in comps])) for k in comps[0]}
        observed = out["pooled"]["composite"]["contrasts"].get("E-D", {}).get("difference")
        effects = {"smallest_effect_0.10": SMALLEST_EFFECT}
        if observed is not None and abs(observed) > 1e-9:
            effects["observed"] = abs(observed)
        out["variance_components"] = comp
        out["power"] = {
            name: {
                f"runs={r},worlds={w}": simulate_power(comp, eff, r, w)
                for r in POWER_RUNS
                for w in POWER_WORLDS
            }
            for name, eff in effects.items()
        }
    out["controlled_share"] = {
        a: float(
            np.mean(
                [
                    r["controlled_share"]
                    for r in test
                    if r["arm"] == a and r["controlled_share"] is not None
                ]
                or [float("nan")]
            )
        )
        for a in sorted({r["arm"] for r in test})
    }
    out["shortcut_diagnostics"] = shortcut_diagnostics(folder, test, base)
    return out


def shortcut_diagnostics(
    folder: Path, test: list[dict[str, Any]], base: list[dict[str, Any]]
) -> dict[str, Any]:
    path = folder / "floors.jsonl"
    if not path.exists():
        return {}
    floors = {r["seed"]: r for r in read_jsonl(path)}

    def agreement(rows: list[dict[str, Any]]) -> float:
        shares = []
        for r in rows:
            edges = r.get("graph_edges") or []
            ref = {tuple(e) for e in floors[r["seed"]]["graph_sort_r2_desc"]["edges"]}
            if edges:
                shares.append(sum(tuple(e) in ref for e in edges) / len(edges))
        return float(np.mean(shares)) if shares else float("nan")

    out: dict[str, Any] = {"r2_agreement": {"no_note": agreement(base)}}
    for a in sorted({r["arm"] for r in test}):
        out["r2_agreement"][a] = agreement([r for r in test if r["arm"] == a])
    out["hint_floor_graph_skill"] = {
        name: float(
            np.mean([f[name]["graph"] for f in floors.values() if f[name]["graph"] is not None])
        )
        for name in ("graph_sort_r2_desc", "graph_question", "graph_question_skeleton")
    }
    return out


if __name__ == "__main__":  # pragma: no cover
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/pilot")
    result = analyse(folder)
    (folder / "analysis.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1)[:4000])
