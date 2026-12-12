"""Fit and freeze MathMage-D's artifact on development data (the fourth wave's fresh sets; no API calls).

For each team (lane = open-weight, sat26 = 2026 team) MathMage-D adds, to the frozen MathMage-16:
  1. the echo-aware revision likelihood (d_plus, d_minus, k_echo; scripts/v8_mathmage_d.py), MAP-fitted with weak
     N(0, 2^2) priors on every recorded debate + program round-2 revision of the team's fourth-wave fresh set
     (runs/live_20261018/program_v7/<package>/fresh_debate_p, whose stage-0 pool is MathMage-16's own);
  2. one price threshold mu_D for every purchase (MathMage-16's scaffolds and peer revisions), chosen by the paper's
     knee rule (the cheapest operating point within one percentage point of the best development accuracy) on the
     development curve, computed with 2-fold family cross-fitted revision parameters so that no unit is scored with
     parameters fitted on it;
  3. frozen per-model cost estimates of one revision (median recorded round-2 cost).
The fifth wave (plan_v8b.json) binds the artifact's hash before any of its calls.

    python scripts/v8_fit_d.py --out runs/live_20261018/program_v8/mathmage_d_artifact.json [--procs 6]
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import v8_mathmage_d as MD  # noqa: E402
from mathmage.experiments.artifacts import digest, file_digest  # noqa: E402
from mathmage.team.posterior import PosteriorParams  # noqa: E402

RUNS = REPO / "runs/live_20261018"
TEAMS = {
    "sat26": {"mm": RUNS / "program_v6/sat26/fresh_mm", "artifact": RUNS / "program_v6/offline_sat26/artifacts.json",
              "debate_p": RUNS / "program_v7/sat26/fresh_debate_p",
              "grid": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 23.15]},
    "lane": {"mm": RUNS / "program_v6/lane/fresh_mm", "artifact": RUNS / "program_open/offline_open/artifacts.json",
             "debate_p": RUNS / "program_v7/lane/fresh_debate_p",
             "grid": [0.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 420.31]},
}
MODE = "both"           # single revisions and the full round of the members not yet revised
EPSILON = 0.002         # MathMage-16's value floor
KNEE_POINTS = 0.01      # knee rule: within one percentage point of the best development accuracy


def _registry():
    sys.path.insert(0, str(REPO / "paper"))
    import v6_results as V6R  # noqa: WPS433  (registry of every evaluation item, incl. the fourth wave)
    return V6R.Registry6()


def load_units(team: str):
    cfg = TEAMS[team]
    reg = _registry()
    units = []
    for fp in sorted((cfg["mm"] / "agent").glob("*.json")):
        dp_path = cfg["debate_p"] / "graded" / fp.name
        if not dp_path.exists():
            continue
        rec = json.loads(fp.read_text(encoding="utf-8"))
        g = json.loads((cfg["mm"] / "graded" / fp.name).read_text(encoding="utf-8"))
        rec["_grades"] = g["candidate_grades"]
        rec["_graded_anytime"] = g["anytime"]
        dp = json.loads(dp_path.read_text(encoding="utf-8"))
        revs = {int(s["k"]): (s["model_key"], s["answer"] or None, float(s["resource_cost_usd"]), bool(s["correct"]))
                for s in dp["samples"] if s["model_key"] != "program"}
        units.append({"name": fp.name, "rec": rec, "revs": revs, "fmt": reg[rec["item_id"]].answer_format,
                      "family": g.get("family_id", rec["item_id"]), "benchmark": g["benchmark"],
                      "item_id": rec["item_id"], "seed": int(g.get("seed", 0))})
    return units


def cal_terms(units, params):
    out = []
    for u in units:
        s, truth = MD.calibration_terms(u["rec"], params, u["fmt"], u["revs"])
        out.append((s, truth, [(u["revs"][i][0], u["revs"][i][1]) for i in sorted(u["revs"])]))
    return out


def cost_estimates(units):
    costs = defaultdict(list)
    for u in units:
        for mk, _, c, _ in u["revs"].values():
            if c > 0:
                costs[mk].append(c)
    return {mk: float(median(v)) for mk, v in sorted(costs.items())}


def _score_chunk(args):
    team, names, rev_by_fold, est, grid, fold_of = args
    cfg = TEAMS[team]
    params = PosteriorParams.from_dict(json.loads(cfg["artifact"].read_text(encoding="utf-8"))["posterior_params"])
    units = [u for u in load_units(team) if u["name"] in names]
    rows = []
    for u in units:
        rev = MD.RevisionParams(**rev_by_fold[fold_of[u["family"]]])
        for mu in grid:
            r = MD.mathmage_d(u["rec"], params, rev, mu, u["fmt"], u["revs"], est, epsilon=EPSILON, mode=MODE)
            rows.append({"name": u["name"], "benchmark": u["benchmark"], "mu": mu, "correct": r["correct"],
                         "cost": r["cost"], "bought": len(r["bought"])})
    return rows


def macro(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["benchmark"]].append(r["correct"])
    return float(np.mean([np.mean(v) for v in by.values()]))


def fit_team(team: str, procs: int):
    cfg = TEAMS[team]
    params = PosteriorParams.from_dict(json.loads(cfg["artifact"].read_text(encoding="utf-8"))["posterior_params"])
    units = load_units(team)
    est = cost_estimates(units)
    full, nll = MD.fit_revision(cal_terms(units, params), params)
    fold_of = {u["family"]: zlib.crc32(u["family"].encode()) % 2 for u in units}
    rev_by_fold = {}
    for k in (0, 1):
        r, _ = MD.fit_revision(cal_terms([u for u in units if fold_of[u["family"]] != k], params), params)
        rev_by_fold[k] = r.to_dict()
    names = [u["name"] for u in units]
    chunks = [names[i::procs] for i in range(procs)]
    with ProcessPoolExecutor(max_workers=procs) as pool:
        parts = list(pool.map(_score_chunk, [(team, set(c), rev_by_fold, est, cfg["grid"], fold_of) for c in chunks]))
    rows = [r for part in parts for r in part]
    curve = []
    for mu in cfg["grid"]:
        sel = [r for r in rows if r["mu"] == mu]
        curve.append({"mu": mu, "accuracy": macro(sel), "cost_usd": float(np.mean([r["cost"] for r in sel])),
                      "revisions_per_unit": float(np.mean([r["bought"] for r in sel])), "n": len(sel)})
    best = max(c["accuracy"] for c in curve)
    eligible = [c for c in curve if c["accuracy"] >= best - KNEE_POINTS]
    knee = min(eligible, key=lambda c: (c["cost_usd"], -c["mu"]))
    return {"revision": full.to_dict(), "revision_nll_per_unit": nll, "revision_by_fold": rev_by_fold,
            "mu_star_16": float(json.loads(cfg["artifact"].read_text(encoding="utf-8"))["mu_star"]),
            "mu_D": knee["mu"], "knee_point": knee, "development_curve": curve, "cost_estimate_usd": est,
            "epsilon": EPSILON, "mode": MODE, "max_revisions": 3,
            "development_data": {"mathmage16": str(cfg["mm"].relative_to(REPO)),
                                 "revisions": str(cfg["debate_p"].relative_to(REPO)), "units": len(units),
                                 "units_sha256": digest(sorted(names))},
            "posterior_artifact_sha256": file_digest(cfg["artifact"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--procs", type=int, default=6)
    parser.add_argument("--teams", default="sat26,lane")
    args = parser.parse_args()
    out = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "method": "MathMage-D",
           "code_sha256": {"v8_mathmage_d.py": file_digest(REPO / "scripts/v8_mathmage_d.py"),
                           "v8_fit_d.py": file_digest(Path(__file__))},
           "knee_rule": "cheapest development operating point within one percentage point of the best development "
                        "accuracy (2-fold family cross-fitted revision parameters)",
           "prior": "independent N(0, 2^2) on d_plus, d_minus and logit(k_echo)", "teams": {}}
    for team in args.teams.split(","):
        out["teams"][team] = fit_team(team, args.procs)
        t = out["teams"][team]
        print(f"{team}: revision={t['revision']} mu_D={t['mu_D']} knee={t['knee_point']} est={t['cost_estimate_usd']}",
              flush=True)
        for c in t["development_curve"]:
            print(f"   mu={c['mu']:8.2f} acc={100 * c['accuracy']:.2f} cost={c['cost_usd']:.5f} revs={c['revisions_per_unit']:.2f}",
                  flush=True)
    out["sha256"] = digest({k: v for k, v in out.items()})
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"file": str(path), "sha256": out["sha256"]}))


if __name__ == "__main__":
    main()
