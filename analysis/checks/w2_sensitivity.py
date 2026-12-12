"""W2 sensitivity of the fifth wave's prespecified contrasts to the weighting of its cells (offline; no API calls).

Recomputes, per team, MathMage (MathMage-D) against the five prespecified baselines (Holm over the five) and MathMage
without revision (mu*) against the same five (its own Holm family) under three weightings:
  six    the paper's macro: six contest cells weighted equally (HMMT Nov. Guts and HMMT Nov. other separate)
  micro  every problem weighted equally (one cell)
  five   every contest weighted equally (the two HMMT November cells merged into one contest)
and three scopes: both batches (b+c, 144 problems), batch b alone (117), batch c alone (27; descriptive).
Intervals: the paper's family-clustered bootstrap crossed with seeds (analysis/v4_results.bootstrap via v6's cache,
seed 0, 2000 draws), p = 2 min(P(d<=0), P(d>=0)), Holm within each family of five.

Reads the recorded runs and results/tables/v8_wave5_units/*_bc.json; writes only to results/checks/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import netguard  # noqa: E402,F401  (blocks every outbound connection in this process)

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import v6_results as V6R  # noqa: E402  (grading guard + cached bootstrap)
import v8_results as R8  # noqa: E402
import results as R  # noqa: E402
from mathmage.analysis.stats import holm  # noqa: E402

V4R = V6R.V4R
SAMPLES = 2000
OUT_T = REPO / "results/tables"
BATCH_C = "hmmt_nov_2026"


def f(u):
    return {**u, "final_correct": float(u["final_correct"]), "seed": int(u.get("seed", 0)),
            "family_id": u.get("family_id", u["item_id"])}


def vote_units(rows):
    return [f(R.base(r, bool(r["initial_correct"]), sum(R.call_cost(r, "stage0", f"member={i}") for i in range(3))))
            for r in rows]


def reweight(units, how):
    if how == "six":
        return [dict(u) for u in units]
    if how == "micro":
        return [{**u, "benchmark": "all"} for u in units]
    if how == "five":
        return [{**u, "benchmark": BATCH_C if u["benchmark"] == "hmmt_nov_2026_guts" else u["benchmark"]} for u in units]
    raise ValueError(how)


def scope(units, which):
    if which == "bc":
        return list(units)
    if which == "b":
        return [u for u in units if u["benchmark"] != BATCH_C]
    if which == "c":
        return [u for u in units if u["benchmark"] == BATCH_C]
    raise ValueError(which)


def pct(x):
    return round(100 * float(x), 2)


def con(a, b):
    c = V4R.contrast(a, b, SAMPLES)
    return {"estimate": pct(c["estimate"]), "low": pct(c["low"]), "high": pct(c["high"]), "p": c["p"], "n": c["n"],
            "wins": int(c["wins"]), "losses": int(c["losses"])}


def main():
    t0 = time.time()
    reg8 = R8.Registry8(V6R.Registry6())
    stored = json.loads((OUT_T / "v8_results.json").read_text(encoding="utf-8"))
    report = {"samples": SAMPLES, "teams": {}}
    for package in ("sat26", "lane"):
        rows = R8.wave5_rows(package, ("b", "c"))
        batch_of = {r["item_id"]: r["_batch"] for r in rows}
        assert all((batch_of[r["item_id"]] == "c") == (r["benchmark"] == BATCH_C) for r in rows), "batch/benchmark"
        w = json.loads((OUT_T / "v8_wave5_units" / f"{package}_bc.json").read_text(encoding="utf-8"))
        if package == "sat26":
            sc = [f(R8.unit_of(r, r["final_correct"], r["resource_cost_usd"]))
                  for r in R8.wave5_job(package, "sc_best", ("b", "c")).values()]
            sc_name = "SC@5 (GPT-5-mini)"
        else:
            sc = [f(u) for u in V4R.pooled_sc(rows, reg8, [5])[5]]
            sc_name = "SC@5 (pooled seeds)"
        t1 = time.time()
        _k, _l, art_rel = R8.WAVE5_STUDY[package]
        art = json.loads((REPO / "runs/live_20261018" / art_rel).read_text(encoding="utf-8"))
        study = V6R.SAT26 if package == "sat26" else V6R.OPEN
        mm = V4R.mathmage_methods(rows, study, art, reg8)
        print(f"[{package}] stage-0 methods in {time.time() - t1:.0f} s", flush=True)
        methods = {"vote": vote_units(rows), sc_name: sc,
                   "weighted vote + program": [f(u) for u in mm["weighted vote + program"]],
                   "USC + program": [f(u) for u in w["USC + program"]],
                   "MoA + program": [f(u) for u in w["MoA + program"]],
                   "debate + program": [f(u) for u in w["debate + program"]],
                   "adaptive debate + program": [f(u) for u in w["adaptive debate + program"]],
                   "mu*": [f(u) for u in w["mu*"]], "MathMage-D": [f(u) for u in w["MathMage-D"]]}
        # the hand-built vote must equal the paper's (V4R.mathmage_methods) unit for unit
        mv = {(u["item_id"], int(u["seed"])): float(u["final_correct"]) for u in mm["vote"]}
        assert all(abs(mv[(u["item_id"], u["seed"])] - u["final_correct"]) < 1e-12 for u in methods["vote"]), "vote"
        mu16 = {(u["item_id"], int(u["seed"])): float(u["final_correct"]) for u in mm["mu*"]}
        assert all(abs(mu16[(u["item_id"], u["seed"])] - u["final_correct"]) < 1e-12 for u in methods["mu*"]), "mu*"
        primary = ["vote", sc_name, "USC + program", "MoA + program", "debate + program"]
        team = {"n_units": len(methods["MathMage-D"]), "n_problems": len({u["item_id"] for u in methods["MathMage-D"]}),
                "batch_counts": {b: sum(1 for v in batch_of.values() if v == b) for b in ("b", "c")},
                "benchmarks": sorted({u["benchmark"] for u in methods["MathMage-D"]}), "check": {}, "results": {}}
        # reproduce the paper's six-cell primary contrasts exactly (Table 17 / v8_results.json)
        st = stored["wave5"]["teams"][package]["primary"]
        for name in primary:
            c = V4R.contrast(methods["MathMage-D"], methods[name], SAMPLES)
            s = st[f"MathMage-D vs {name}"]
            team["check"][name] = {"mine": [c["estimate"], c["low"], c["high"], c["p"]],
                                   "stored": [s["estimate"], s["low"], s["high"], s["p"]],
                                   "equal": all(abs(x - y) < 1e-12 for x, y in zip(
                                       [c["estimate"], c["low"], c["high"], c["p"]],
                                       [s["estimate"], s["low"], s["high"], s["p"]]))}
        print(f"[{package}] check vs stored: " + ", ".join(f"{k} {v['equal']}" for k, v in team["check"].items()),
              flush=True)
        for how in ("six", "micro", "five"):
            for which in ("bc", "b", "c"):
                m = {k: reweight(scope(v, which), how) for k, v in methods.items()}
                block = {"accuracy": {}, "primary": {}, "mm16": {}, "secondary": {}}
                for k, v in m.items():
                    s = V6R.summarize(v, SAMPLES)
                    block["accuracy"][k] = {"acc": pct(s["macro"]), "low": pct(s["low"]), "high": pct(s["high"]),
                                            "se": pct(s["sd"]), "cost_per_1k": round(1000 * s["cost"], 3)}
                for name in primary:
                    block["primary"][name] = con(m["MathMage-D"], m[name])
                    block["mm16"][name] = con(m["mu*"], m[name])
                for fam in ("primary", "mm16"):
                    keys = list(block[fam])
                    for k2, adj in zip(keys, holm([block[fam][k2]["p"] for k2 in keys])):
                        block[fam][k2]["holm_p"] = float(adj)
                    block[f"{fam}_passed"] = sum(block[fam][k2]["holm_p"] < 0.05 for k2 in keys)
                block["secondary"]["MathMage-D vs adaptive debate + program"] = con(m["MathMage-D"],
                                                                                   m["adaptive debate + program"])
                block["secondary"]["MathMage-D vs mu*"] = con(m["MathMage-D"], m["mu*"])
                block["secondary"]["MathMage-D vs weighted vote + program"] = con(m["MathMage-D"],
                                                                                 m["weighted vote + program"])
                ranked = sorted(block["accuracy"].items(), key=lambda kv: -kv[1]["acc"])
                block["most_accurate"] = ranked[0][0]
                block["ranking"] = [(k, v["acc"]) for k, v in ranked]
                team["results"][f"{how}:{which}"] = block
                V6R._BOOT_CACHE.clear()
                print(f"[{package}] {how}:{which} MD {block['accuracy']['MathMage-D']['acc']} passed "
                      f"{block['primary_passed']}/5 (mu* {block['mm16_passed']}/5) "
                      f"best={block['most_accurate']} ({time.time() - t0:.0f} s)", flush=True)
        report["teams"][package] = team
    (REPO / "results" / "checks").mkdir(parents=True, exist_ok=True)
    (REPO / "results" / "checks" / "w2_sensitivity.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
