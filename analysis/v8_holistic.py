"""Every method against MathMage on every problem it was run on (post hoc, descriptive; no API calls).

    python analysis/v8_holistic.py --cache <units_cache.pkl> [--samples 2000]

Pools the eight evaluation sets: the six sets of the first four waves (E1 and the SAT-style 2025-26 contests on the
SAT-style team; the 2026 team's fourth-wave set; E2, the open roster's 2025-26 contests and the open-weight team's
fourth-wave set) and the fifth wave on both of its teams. MathMage is MathMage-D, as in Tables 1-2: held-out replays on
the four earlier held-out sets, cross-fitted on the fourth wave's sets (its revision term's development data) and
prospective on the fifth wave. Two scopes are reported: every set ("all") and the out-of-sample sets only ("oos",
the fourth wave's sets left out).

Self-consistency on the 240 AIME 2025 units shared by E2 and the open roster's contests takes the contests' definition
(E2's is a pooled-seed SC@5 run on AIME only), so the pooled SC matches Table 2 wherever Table 2 shows it.

Each method is compared with MathMage on exactly the units it was run on (paired on team, item and seed), so a method
run on fewer sets is compared on fewer problems. Units are tagged with their team (items recur across teams) and a unit
shared by two sets of one team (E1 with the SAT-style contests, E2 with the open roster's contests) enters once. Macro
accuracy weights every team-benchmark cell equally; the bootstrap resamples problem families within cells, crossed with
seeds. Cost ratios are geometric means over the sets of (method's mean cost / MathMage's mean cost on the same units).

Writes results/tables/v8_holistic.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    sys.path.insert(0, str(p))
OUT_T = REPO / "results/tables"

# set -> (team tag, package, set tag of the v8a parity runs, debate job); the fourth wave's sets have no v8a runs
HELDOUT = {"E1": ("sat", "main", "E1", "debate_p_partial"), "sat216": ("sat", "main", "sat_matharena", "debate_p_partial"),
           "E2": ("open", "lane", "E2", "debate_p"), "open1968": ("open", "lane", "open_matharena", "debate_p")}
DEV = {"fresh26": "sat26", "fresh_open": "open"}
PLUS = {"main": {"USC + program": "usc_p", "MoA + program": "moa_p", "debate + program": "debate_p_partial"},
        "lane": {"USC + program": "usc_p", "MoA + program": "moa_p", "debate + program": "debate_p"}}
SC_NAME = {"E1": "SC", "sat216": "SC", "fresh26": "SC@5 (GPT-5-mini)", "E2": "SC@5 (pooled seeds, AIME only)",
           "open1968": "SC", "fresh_open": "SC@5 (pooled seeds)"}
# the methods compared, in table order: (label, key)
METHODS = (("Majority vote", "vote"), ("Self-consistency", "SC"), ("Program first", "program first"),
           ("Weighted vote + program", "weighted vote + program"), ("USC + program", "USC + program"),
           ("MoA + program", "MoA + program"), ("Debate + program", "debate + program"),
           ("Adaptive debate + program", "adaptive debate + program"), ("MathMage without revision", "mu*"),
           ("USC (as first run)", "USC"), ("MoA (as first run)", "MoA"), ("Debate (as first run)", "debate"))
FAMILY = ("vote", "SC", "program first", "weighted vote + program", "USC + program", "MoA + program",
          "debate + program", "adaptive debate + program", "mu*")


def tagged(units, team):
    return [{**u, "benchmark": f"{team}|{u['benchmark']}", "family_id": f"{team}|{u.get('family_id', u['item_id'])}",
             "item_id": f"{team}|{u['item_id']}", "seed": int(u.get("seed", 0))} for u in units]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="the v8_noncall unit cache")
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()
    import v6_results as V6R                                   # installs the grading guard first
    import v8_noncall as NC
    import v8_results as R8
    import v7_results as V7
    from mathmage.analysis.stats import holm
    V4R = V6R.V4R
    reg6 = V6R.Registry6()
    reg8 = R8.Registry8(reg6)
    md_units = json.loads((OUT_T / "v8_md_units.json").read_text(encoding="utf-8"))
    sets = NC.load(args.cache)

    per_set = {}                                               # set -> {"team", "scope", "methods": {key: units}}
    for key, (team, package, tag, job) in HELDOUT.items():
        m = sets[key]["methods"]
        methods = {k: m[k] for k in ("vote", "program first", "weighted vote + program", "mu*", "USC", "MoA", "debate")}
        methods["SC"] = m[SC_NAME[key]]
        for name, j in PLUS[package].items():
            methods[name] = R8.plus_outcomes(package, j, tag)
        debate = {(d["item_id"], int(d.get("seed", 0))): d for d in R8.graded8(package, job)
                  if tag in (d.get("sets") or [])}
        methods["adaptive debate + program"] = R8.adaptive_debate(sets[key]["rows"], debate, reg8)
        methods["MathMage"] = md_units[key]
        per_set[key] = {"team": team, "scope": "oos", "methods": methods}
        print(f"[holistic] {key}: " + ", ".join(f"{k} {len(v)}" for k, v in methods.items()), flush=True)
    for key, team in DEV.items():
        m = sets[key]["methods"]
        methods = {k: m[k] for k in ("vote", "program first", "weighted vote + program", "mu*", "USC", "MoA", "debate",
                                     "USC + program", "MoA + program", "debate + program")}
        methods["SC"] = m[SC_NAME[key]]
        _always, adaptive, stats = NC.adaptive_debate(NC.debate_records(NC.DEBATE_P_JOBS[key], None), reg6, True,
                                                      sets[key]["rows"])
        methods["adaptive debate + program"] = adaptive
        methods["MathMage"] = md_units[key]
        per_set[key] = {"team": team, "scope": "dev", "methods": methods}
        print(f"[holistic] {key}: " + ", ".join(f"{k} {len(v)}" for k, v in methods.items()), flush=True)
    for package, team in (("sat26", "sat26"), ("lane", "open")):
        rows = R8.wave5_rows(package, ("b", "c"))
        _k, _l, art_rel = R8.WAVE5_STUDY[package]
        art = json.loads((REPO / "runs/live_20261018" / art_rel).read_text(encoding="utf-8"))
        study = V6R.SAT26 if package == "sat26" else V6R.OPEN
        mm = V4R.mathmage_methods(rows, study, art, reg8)
        w = json.loads((OUT_T / "v8_wave5_units" / f"{package}_bc.json").read_text(encoding="utf-8"))
        if package == "sat26":
            sc = [R8.unit_of(r, r["final_correct"], r["resource_cost_usd"])
                  for r in R8.wave5_job(package, "sc_best", ("b", "c")).values()]
        else:
            sc = V4R.pooled_sc(rows, reg8, [5])[5]
        methods = {"vote": mm["vote"], "SC": sc, "weighted vote + program": mm["weighted vote + program"],
                   "USC + program": w["USC + program"], "MoA + program": w["MoA + program"],
                   "debate + program": w["debate + program"],
                   "adaptive debate + program": w["adaptive debate + program"], "mu*": w["mu*"],
                   "MathMage": w["MathMage-D"]}
        methods["program first"] = V7.rule_rows(rows, reg8, V7.training_weights(
            "sat26" if package == "sat26" else "open"))["program first"]
        per_set[f"wave5:{package}"] = {"team": team, "scope": "oos", "methods": methods}
        print(f"[holistic] wave5:{package}: " + ", ".join(f"{k} {len(v)}" for k, v in methods.items()), flush=True)

    report = {"sets": {k: {"team": v["team"], "scope": v["scope"], "n": len(v["methods"]["MathMage"])}
                       for k, v in per_set.items()}, "scopes": {}}
    for scope in ("all", "oos"):
        keys = [k for k, v in per_set.items() if scope == "all" or v["scope"] == "oos"]
        pooled, mismatch = {}, {}
        for k in keys:
            team = per_set[k]["team"]
            for name, units in per_set[k]["methods"].items():
                bucket = pooled.setdefault(name, {})
                for u in tagged(units, team):
                    kk = (u["item_id"], u["seed"])
                    if kk in bucket:
                        if abs(bucket[kk]["final_correct"] - u["final_correct"]) > 1e-9:
                            mismatch[name] = mismatch.get(name, 0) + 1
                        if name != "SC":          # SC: the later set's definition wins (the open roster's contests
                            continue              # over E2's AIME-only pooled-seed SC, as in Table 2)
                    bucket[kk] = u
        md_all = list(pooled["MathMage"].values())
        out = {"n_units": len(md_all), "n_problems": len({u["item_id"] for u in md_all}), "sets": keys,
               "shared_unit_mismatches": mismatch, "MathMage": V6R.summarize(md_all, args.samples), "methods": {}}
        for label, name in METHODS:
            if name not in pooled:
                continue
            units = list(pooled[name].values())
            on = {(u["item_id"], u["seed"]) for u in units}
            md_on = [u for u in md_all if (u["item_id"], u["seed"]) in on]
            ratios, set_leads = [], {}
            for k in keys:
                b = per_set[k]["methods"].get(name)
                if not b:
                    continue
                bk = {(u["item_id"], int(u.get("seed", 0))) for u in b}
                mdk = [u for u in per_set[k]["methods"]["MathMage"] if (u["item_id"], int(u.get("seed", 0))) in bk]
                cb, cm = np.mean([u["cost_usd"] for u in b]), np.mean([u["cost_usd"] for u in mdk])
                if cb > 0 and cm > 0:
                    ratios.append(cb / cm)
                # the set's paired lead (point estimate): MathMage minus the method on the units both ran
                mk = {(u["item_id"], int(u.get("seed", 0))) for u in mdk}
                bb = [u for u in b if (u["item_id"], int(u.get("seed", 0))) in mk]
                if bb and mdk:
                    set_leads[k] = float(V4R.macro_accuracy(mdk) - V4R.macro_accuracy(bb))
            out["methods"][name] = {
                "label": label, "n_units": len(units), "n_problems": len({u["item_id"] for u in units}),
                "sets": [k for k in keys if per_set[k]["methods"].get(name)],
                "accuracy": V6R.summarize(units, args.samples), "MathMage": V6R.summarize(md_on, args.samples),
                "contrast": V4R.contrast(md_all, units, args.samples),
                "set_leads": set_leads, "sets_ahead": sum(v > 1e-9 for v in set_leads.values()),
                "sets_n": len(set_leads),
                "cost_ratio_geo": float(math.exp(np.mean(np.log(ratios)))) if ratios else None,
                "cost_ratio_min": float(min(ratios)) if ratios else None,
                "cost_ratio_max": float(max(ratios)) if ratios else None}
            V6R._BOOT_CACHE.clear()
        fam = [n for n in FAMILY if n in out["methods"] and out["methods"][n]["contrast"]]
        for n, adj in zip(fam, holm([out["methods"][n]["contrast"]["p"] for n in fam])):
            out["methods"][n]["contrast"]["holm_p"] = float(adj)
        report["scopes"][scope] = out

    def js(x):
        if isinstance(x, dict):
            return {str(k): js(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [js(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    (OUT_T / "v8_holistic.json").write_text(json.dumps(js(report), indent=1), encoding="utf-8")
    lines = ["# Every method against MathMage on every problem it was run on (post hoc, descriptive)", ""]
    for scope, out in report["scopes"].items():
        s = out["MathMage"]
        lines += [f"## Scope: {scope} ({out['n_units']} MathMage units, {out['n_problems']} team-problems; sets "
                  f"{', '.join(out['sets'])}; MathMage {100 * s['macro']:.1f})",
                  f"Shared-unit mismatches: {out['shared_unit_mismatches'] or 'none'}", "",
                  "| Method | units | problems | sets | method acc. | MathMage acc. | MathMage - method [95% CI] | p | Holm p | "
                  "wins/losses | cost x MathMage (geo; range) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, b in out["methods"].items():
            c = b["contrast"]
            lines.append(
                f"| {b['label']} | {b['n_units']} | {b['n_problems']} | {len(b['sets'])} | {100 * b['accuracy']['macro']:.1f} | "
                f"{100 * b['MathMage']['macro']:.1f} | {100 * c['estimate']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}] | "
                f"{c['p']:.3f} | {c.get('holm_p', float('nan')):.3f} | {c['wins']}/{c['losses']} | "
                f"ahead on {b['sets_ahead']}/{b['sets_n']} sets | "
                f"{b['cost_ratio_geo']:.2f} ({b['cost_ratio_min']:.2f}-{b['cost_ratio_max']:.2f}) |")
        lines.append("")
    (OUT_T / "v8_holistic.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
