"""MathMage-D against its baselines pooled over every out-of-sample set (post hoc, descriptive; no API calls).

    python analysis/v8_pooled.py --cache <units_cache.pkl> [--samples 2000]

Out of sample means the four held-out sets of the first four waves (E1 and the SAT-style 2025-26 contests on the
SAT-style team; E2 and the open roster's 2025-26 contests on the open-weight team), replayed with the revision
likelihood fitted on the fourth wave, and the fifth wave (batches b and c) on both of its teams. The fourth wave's
fresh sets, the revision term's development data, are left out.

Units are pooled with their team in benchmark, family AND item_id: V4R.contrast pairs units on (item_id, seed), and
the sets share items across teams (E1/E2 AIME, the two MathArena sets, both fifth-wave teams at seed 0). Units shared
by two sets of one team (E1 with the SAT-style contests, E2 with the open roster's contests) enter once. Macro accuracy
weights every team-benchmark cell equally; the bootstrap resamples families within cells (crossed with seeds).

Writes results/tables/v8_pooled.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    sys.path.insert(0, str(p))
OUT_T = REPO / "results/tables"
HELDOUT = {"E1": ("sat", "main", "E1", "debate_p_partial"), "sat216": ("sat", "main", "sat_matharena", "debate_p_partial"),
           "E2": ("open", "lane", "E2", "debate_p"), "open1968": ("open", "lane", "open_matharena", "debate_p")}
PLUS = {"main": {"USC + program": "usc_p", "MoA + program": "moa_p", "debate + program": "debate_p_partial"},
        "lane": {"USC + program": "usc_p", "MoA + program": "moa_p", "debate + program": "debate_p"}}
BASELINES = ("debate + program", "USC + program", "MoA + program", "mu*", "weighted vote + program", "posterior")
STAGE0 = ("weighted vote + program", "posterior")       # stage-0 rules: the ability-weighted vote and the posterior's pick


def tagged(units, team):
    return [{**u, "benchmark": f"{team}|{u['benchmark']}", "family_id": f"{team}|{u.get('family_id', u['item_id'])}",
             "item_id": f"{team}|{u['item_id']}", "seed": int(u.get("seed", 0))} for u in units]


def wave5_stage0(V6R, R8):
    """The fifth wave's stage-0 rules, from the recorded MathMage rows (no replay)."""
    V4R = V6R.V4R
    reg = R8.Registry8(V6R.Registry6())
    out = {}
    for package in ("sat26", "lane"):
        rows = R8.wave5_rows(package, ("b", "c"))
        _key, _label, art_rel = R8.WAVE5_STUDY[package]
        artifact = json.loads((REPO / "runs/live_20261018" / art_rel).read_text(encoding="utf-8"))
        study = V6R.SAT26 if package == "sat26" else V6R.OPEN
        methods = V4R.mathmage_methods(rows, study, artifact, reg)
        out[package] = {k: methods[k] for k in STAGE0 if methods.get(k)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="the v8_noncall unit cache (held-out mu* units)")
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()
    import v6_results as V6R
    import v8_noncall as NC
    import v8_results as R8
    V4R = V6R.V4R
    md_units = json.loads((OUT_T / "v8_md_units.json").read_text(encoding="utf-8"))
    sets = NC.load(args.cache)

    per_set, pooled = {}, {m: {} for m in ("MathMage-D",) + BASELINES}
    mismatch = {}

    def add(team, method, units):
        bucket = pooled[method]
        for u in tagged(units, team):
            k = (u["item_id"], u["seed"])
            if k in bucket:                                    # a unit shared by two sets of one team enters once
                if abs(bucket[k]["final_correct"] - u["final_correct"]) > 1e-9:
                    mismatch[method] = mismatch.get(method, 0) + 1
                continue
            bucket[k] = u

    for key, (team, package, tag, _job) in HELDOUT.items():
        md = md_units[key]
        methods = {name: R8.plus_outcomes(package, job, tag) for name, job in PLUS[package].items()}
        for name in ("mu*",) + STAGE0:
            methods[name] = sets[key]["methods"][name]
        per_set[key] = {"team": team, "n": len(md), "contrasts": {}, "cost_share": {}}
        add(team, "MathMage-D", md)
        for name, units in methods.items():
            add(team, name, units)
            per_set[key]["contrasts"][name] = V4R.contrast(md, units, args.samples)
            keys = {(u["item_id"], int(u.get("seed", 0))) for u in units}
            c_md = np.mean([u["cost_usd"] for u in md if (u["item_id"], int(u["seed"])) in keys])
            c_b = np.mean([u["cost_usd"] for u in units])
            per_set[key]["cost_share"][name] = float(c_md / c_b) if c_b else None
    stage0 = wave5_stage0(V6R, R8)
    for package, team in (("sat26", "sat26"), ("lane", "lane")):
        w = json.loads((OUT_T / "v8_wave5_units" / f"{package}_bc.json").read_text(encoding="utf-8"))
        w.update(stage0.get(package, {}))
        md = w["MathMage-D"]
        key = f"wave5:{package}"
        per_set[key] = {"team": team, "n": len(md), "contrasts": {}, "cost_share": {}}
        add(team, "MathMage-D", md)
        for name in BASELINES:
            if name not in w:
                continue
            add(team, name, w[name])
            per_set[key]["contrasts"][name] = V4R.contrast(md, w[name], args.samples)
            per_set[key]["cost_share"][name] = float(np.mean([u["cost_usd"] for u in md])
                                                     / np.mean([u["cost_usd"] for u in w[name]]))

    md_all = list(pooled["MathMage-D"].values())
    report = {"n_units": len(md_all), "shared_unit_mismatches": mismatch, "per_set": per_set, "pooled": {}}
    for name in BASELINES:
        units = list(pooled[name].values())
        c = V4R.contrast(md_all, units, args.samples)
        report["pooled"][name] = {"contrast": c, "MathMage-D": V6R.summarize(
            [u for u in md_all if (u["item_id"], u["seed"]) in pooled[name]], args.samples),
            name: V6R.summarize(units, args.samples), "n_baseline_units": len(units)}

    def js(x):
        if isinstance(x, dict):
            return {str(k): js(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [js(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    (OUT_T / "v8_pooled.json").write_text(json.dumps(js(report), indent=1), encoding="utf-8")

    def f(c):
        if not c:
            return "-"
        return (f"{100 * c['estimate']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}] (p={c['p']:.3f}; "
                f"n={c['n']}; wins {c['wins']}, losses {c['losses']})")
    lines = ["# MathMage-D pooled over every out-of-sample set (post hoc, descriptive)", "",
             f"Units: {len(md_all)} MathMage-D units (four held-out sets + fifth wave b,c; shared units once). "
             f"Shared-unit outcome mismatches between sets of one team: {mismatch or 'none'}.", "",
             "## Pooled", ""]
    for name in BASELINES:
        b = report["pooled"][name]
        lines.append(f"- MathMage-D vs {name}: {f(b['contrast'])}; accuracy {100 * b['MathMage-D']['macro']:.1f} vs "
                     f"{100 * b[name]['macro']:.1f} over {b['n_baseline_units']} baseline units")
    lines += ["", "## Per set (check against v8_md_sets and v8_results)", "",
              "| Set | Baseline | MathMage-D - baseline | MathMage-D cost / baseline cost |", "|---|---|---|---|"]
    for key, s in per_set.items():
        for name, c in s["contrasts"].items():
            share = s["cost_share"].get(name)
            lines.append(f"| {key} | {name} | {f(c)} | {share:.2f} |" if share else f"| {key} | {name} | {f(c)} | - |")
    (OUT_T / "v8_pooled.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
