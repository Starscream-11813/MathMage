"""MathMage-D on the six sets of the first four waves, unit by unit, against every recorded method (read-only; no
API calls).

    python analysis/v8_md_sets.py --cache <units_cache.pkl> [--samples 2000] [--procs 4]

Held-out sets (E1, the SAT-style 2025-26 contests, E2, the open roster's 2025-26 contests) are replayed exactly as in
v8_results.heldout: the open roster with the frozen artifact's revision likelihood, price mu_D and revision costs; the
SAT-style team with the 2026 team's revision likelihood transferred unchanged at MathMage-16's frozen mu* (o3-mini,
retired, never revises). Revisions are the v8a debate + program round-2 calls. The development sets (the fourth
wave's fresh sets) are scored with cross-fitted revision parameters, as in v8_results.dev and the frozen development
curve. Every other method's per-unit outcomes come from the v8_noncall unit cache (the rules, voting, SC, the
program-blind baselines and MathMage-16) and from the v8a parity runs (the program-augmented baselines).

Writes results/tables/v8_md_units.json (per-unit MathMage-D outcomes) and v8_md_sets.{json,md}: every method's
summary and MathMage-D's paired contrast with each (descriptive; unadjusted).
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    sys.path.insert(0, str(p))

OUT_T = REPO / "results/tables"
V8 = REPO / "runs/live_20261018/program_v8"
HELDOUT = {"E1": ("sat", "main", "E1", "debate_p_partial"), "sat216": ("sat", "main", "sat_matharena", "debate_p_partial"),
           "E2": ("open", "lane", "E2", "debate_p"), "open1968": ("open", "lane", "open_matharena", "debate_p")}
DEV = {"fresh26": "sat26", "fresh_open": "lane"}
PLUS = {"main": {"USC + program": "usc_p", "MoA + program": "moa_p", "debate + program": "debate_p_partial"},
        "lane": {"USC + program": "usc_p", "MoA + program": "moa_p", "debate + program": "debate_p"}}


def _chunk(args):
    import v6_results  # noqa: F401  (installs the grading guard here: a hung comparison stops at its deadline)
    params_dict, jobs, mu, est, epsilon, mode = args
    import v8_mathmage_d as MD
    from mathmage.team.posterior import PosteriorParams
    params = PosteriorParams.from_dict(params_dict)
    out = []
    for key, rec, revs, fmt, rev in jobs:
        r = MD.mathmage_d(rec, params, MD.RevisionParams(**rev), mu, fmt, revs, est, epsilon=epsilon, mode=mode)
        out.append((key, r["correct"], r["cost"], len(r["bought"]), r["k"]))
    return out


def replay(jobs, params_dict, mu, est, epsilon, mode, procs):
    chunks = [jobs[i::procs] for i in range(procs)]
    with ProcessPoolExecutor(max_workers=procs) as pool:
        parts = list(pool.map(_chunk, [(params_dict, c, mu, est, epsilon, mode) for c in chunks if c]))
    return {k: (c, cost, b, kk) for part in parts for (k, c, cost, b, kk) in part}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    import v8_noncall as NC
    import v8_results as R8
    import v8_fit_d as FD
    import v6_results as V6R
    V4R = V6R.V4R
    reg = V6R.Registry6()
    sets = NC.load(args.cache)
    art = json.loads((V8 / "mathmage_d_artifact.json").read_text(encoding="utf-8"))
    units_out, report = {}, {}
    index = {}
    for key, (team, package, tag, job) in HELDOUT.items():
        rows = sets[key]["rows"]
        idx = index.setdefault(team, R8.raw_records(team))
        deb = {(d["item_id"], int(d.get("seed", 0))): d for d in R8.graded8(package, job) if tag in (d.get("sets") or [])}
        t = art["teams"]["lane" if team == "open" else "sat26"]
        posterior = json.loads((REPO / ("runs/live_20261018/program_open/offline_open/artifacts.json" if team == "open"
                                        else "runs/live_20261018/program_v3/offline_sat/artifacts.json"))
                               .read_text(encoding="utf-8"))
        mu = t["mu_D"] if team == "open" else float(posterior["mu_star"])
        jobs = []
        for row in rows:
            k = (row["item_id"], int(row.get("seed", 0)))
            if k in deb and k in idx:
                jobs.append((k, idx[k], R8._revisions(deb[k]), reg[row["item_id"]].answer_format, t["revision"]))
        res = replay(jobs, posterior["posterior_params"], mu, t["cost_estimate_usd"], t["epsilon"], t["mode"], args.procs)
        units_out[key] = res
        for name, j in PLUS[package].items():
            sets[key]["methods"][name] = R8.plus_outcomes(package, j, tag)
        print(f"[md] held-out {key}: {len(res)}/{len(rows)}", flush=True)
    for key, package in DEV.items():
        t = art["teams"][package]
        folds = {int(k): v for k, v in t["revision_by_fold"].items()}
        params_dict = json.loads(FD.TEAMS[package]["artifact"].read_text(encoding="utf-8"))["posterior_params"]
        jobs = [((u["item_id"], u["seed"]), u["rec"], u["revs"], u["fmt"], folds[zlib.crc32(u["family"].encode()) % 2])
                for u in FD.load_units(package)]
        res = replay(jobs, params_dict, t["mu_D"], t["cost_estimate_usd"], t["epsilon"], t["mode"], args.procs)
        units_out[key] = res
        print(f"[md] development {key}: {len(res)}/{len(sets[key]['rows'])}", flush=True)
    for key, res in units_out.items():
        meta = {(r["item_id"], int(r.get("seed", 0))): r for r in sets[key]["rows"]}
        md = []
        for k, (c, cost, b, kk) in res.items():
            m = meta[k]
            md.append({"benchmark": m["benchmark"], "item_id": m["item_id"], "family_id": m.get("family_id", m["item_id"]),
                       "seed": k[1], "final_correct": float(c), "cost_usd": float(cost), "revisions": int(b),
                       "stop_index": int(kk)})
        methods = sets[key]["methods"]
        block = {"n": len(md), "complete": len(md) == len(sets[key]["rows"]),
                 "revisions_per_unit": float(np.mean([u["revisions"] for u in md])),
                 "share_with_revision": float(np.mean([u["revisions"] > 0 for u in md])),
                 "methods": {"MathMage-D": V6R.summarize(md, args.samples)}, "contrasts": {}}
        for name, v in methods.items():
            if not v:
                continue
            try:
                block["methods"][name] = V6R.summarize(v, args.samples)
                block["contrasts"][f"MathMage-D vs {name}"] = V4R.contrast(md, v, args.samples)
            except (ValueError, KeyError) as exc:          # e.g. a method run on a subset only
                block["contrasts"][f"MathMage-D vs {name}"] = {"error": str(exc)}
        report[key] = block
        units_out[key] = md
        s = block["methods"]["MathMage-D"]
        print(f"[md] {key}: MathMage-D {100 * s['macro']:.1f} (${s['cost']:.5f}; {block['revisions_per_unit']:.2f} "
              f"revisions/unit)", flush=True)
    OUT_T.mkdir(parents=True, exist_ok=True)
    (OUT_T / "v8_md_units.json").write_text(json.dumps(units_out), encoding="utf-8")

    def js(x):
        if isinstance(x, dict):
            return {str(k): js(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [js(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    (OUT_T / "v8_md_sets.json").write_text(json.dumps(js({"artifact": art["sha256"], "sets": report}), indent=1),
                                           encoding="utf-8")
    lines = ["# MathMage-D on the six earlier sets (held-out replays and cross-fitted development; descriptive)", ""]
    for key, b in report.items():
        lines += [f"## {key} (n = {b['n']}; {b['revisions_per_unit']:.2f} revisions/unit; "
                  f"{100 * b['share_with_revision']:.0f}% of units revise)", "", "| Method | Accuracy | $/problem | MathMage-D - method |",
                  "|---|---|---|---|"]
        for name, s in b["methods"].items():
            c = b["contrasts"].get(f"MathMage-D vs {name}")
            cs = (f"{100 * c['estimate']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}] (p={c['p']:.3f}; n={c['n']})"
                  if c and "estimate" in c else "")
            lines.append(f"| {name} | {100 * s['macro']:.1f} ± {100 * s['sd']:.1f} | {s['cost']:.5f} | {cs} |")
        lines.append("")
    (OUT_T / "v8_md_sets.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)[:6000])


if __name__ == "__main__":
    main()
