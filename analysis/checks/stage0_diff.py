"""(a) + (b): stage-0 posterior vs the ability-weighted vote with the program, unit by unit (read-only; no API calls).

For every set: the logged stage-0 posterior pick, the reconstructed posterior pick, and the ability-weighted vote's
pick (weights sigmoid(theta) from the frozen fit; R.stage0_analysis's rule). Each pick is graded two ways:
  cluster : right if any answer in the chosen cluster is graded right (the convention of every reconstructed rule)
  rep     : right if the answer the engine would return (the cluster's representative, engine._representative) is right
Also, for E1, every Table-36 variant under both conventions.
"""
from __future__ import annotations
import os

import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    sys.path.insert(0, str(p))
OUT = REPO / "results" / "checks"
CACHE = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MATHMAGE_UNITS_CACHE", "units_cache.pkl"))  # the units cache of analysis/v8_holistic.py --cache

import v8_noncall as NC  # noqa: E402  (imports v6_results: grading guard)
import v8_results as R8  # noqa: E402
import results as R  # noqa: E402
from mathmage.grading.equiv import cluster  # noqa: E402

V6R, V4R = NC.V6R, NC.V4R
TOOL = R.TOOL_PHASES
ART = {"sat": REPO / "runs/live_20261018/program_v3/offline_sat/artifacts.json",
       "open": REPO / "runs/live_20261018/program_open/offline_open/artifacts.json",
       "sat26": REPO / "runs/live_20261018/program_v6/offline_sat26/artifacts.json"}


def representative(members):
    """engine._representative: non-tool before tool, stage-0 before later phases, then candidate order."""
    ranked = sorted(members, key=lambda t: (t[1]["phase"] in TOOL, t[1]["phase"] != "stage0", t[0]))
    return ranked[0][1] if ranked else None


def analyse_rows(rows, params_dict, registry):
    variants, full = R.posterior_variants(params_dict)
    units = []
    for row in rows:
        stage0 = [c for c in row["_candidates"] if c["id"].startswith("s0-")]
        fmt = registry[row["item_id"]].answer_format
        grades = row["candidate_grades"]
        ok = lambda c: bool(grades.get(c["id"], {}).get("correct"))  # noqa: E731
        idx = {c["id"]: i for i, c in enumerate(row["_candidates"])}

        def pool_of(include_tool):
            included = [c for c in stage0 if include_tool or c["phase"] not in TOOL]
            pool = [c for c in included if c.get("valid", True) and c.get("answer") is not None]
            labels = cluster([c["answer"] for c in pool], fmt) if pool else []
            return included, pool, labels

        def grade(pool, labels, top):
            if top is None or top < 0:
                return False, False, None
            members = [(idx[c["id"]], c) for c, lab in zip(pool, labels) if lab == top]
            rep = representative(members)
            return (any(ok(c) for _, c in members), ok(rep) if rep else False, rep["id"] if rep else None)

        u = {"item_id": row["item_id"], "benchmark": row["benchmark"], "family_id": row.get("family_id", row["item_id"]),
             "seed": int(row.get("seed", 0)), "variants": {}}
        from mathmage.team.posterior import Evidence, Obs
        for name, (posterior, include_tool, checks) in variants.items():
            included, pool, labels = pool_of(include_tool)
            label_of = {c["id"]: lab for c, lab in zip(pool, labels)}
            obs = [Obs("tool" if c["phase"] in TOOL else c["model_key"], label_of.get(c["id"], -1))
                   for c in included if not (c["phase"] in TOOL and label_of.get(c["id"], -1) < 0)]
            evidence = [Evidence("check_failed" if (c.get("evidence") or {}).get("status") == "failed" else "check_passed",
                                 label_of[c["id"]]) for c in pool
                        if checks and (c.get("evidence") or {}).get("source") == "certificate_program"
                        and (c.get("evidence") or {}).get("status") in ("failed", "partial")]
            C = max(labels, default=-1) + 1
            if C == 0:
                u["variants"][name] = {"top": None, "cluster": False, "rep": False}
                continue
            res = posterior.compute(obs, evidence, C)
            cl, rp, rid = grade(pool, labels, res.best)
            u["variants"][name] = {"top": res.best, "cluster": cl, "rep": rp, "rep_id": rid}
        included, pool, labels = pool_of(True)
        label_of = {c["id"]: lab for c, lab in zip(pool, labels)}

        def pick(weight, members_only=False):
            P = [(c, lab) for c, lab in zip(pool, labels) if not (members_only and c["phase"] in TOOL)]
            if not P:
                return None
            score = defaultdict(float)
            for c, lab in P:
                score[lab] += weight(c)
            return max(score, key=lambda lab: (score[lab], -labels.index(lab)))

        def ability(c):
            key = "tool" if c["phase"] in TOOL else c["model_key"]
            return float(1 / (1 + math.exp(-full.agent(key).theta)))
        for name, top in (("weighted vote + program", pick(ability)), ("vote + program", pick(lambda c: 1.0)),
                          ("vote + program as tie-breaker", pick(lambda c: 1.5 if c["phase"] in TOOL else 1.0))):
            cl, rp, rid = grade(pool, labels, top)
            u["variants"][name] = {"top": top, "cluster": cl, "rep": rp, "rep_id": rid}
        logged_id = (row.get("_steps") or [{}])[0].get("best_candidate")
        u["logged"] = {"top": label_of.get(logged_id), "correct": bool(row["anytime"][0]["correct"]), "id": logged_id}
        # mixed-grade clusters among the stage-0 pool
        by = defaultdict(list)
        for c, lab in zip(pool, labels):
            by[lab].append(ok(c))
        u["mixed_clusters"] = sum(1 for v in by.values() if any(v) and not all(v))
        units.append(u)
    return units


def main():
    sets = NC.load(CACHE)
    reg = V6R.Registry6()
    reg8 = R8.Registry8(reg)
    out = {}
    jobs = [(k, sets[k]["team"], sets[k]["rows"]) for k in NC.SETS]
    for package, team in (("sat26", "sat26"), ("lane", "open")):
        jobs.append((f"wave5_{package}", team, R8.wave5_rows(package, ("b", "c"))))
    for key, team, rows in jobs:
        params = json.loads(ART[team].read_text(encoding="utf-8"))["posterior_params"]
        units = analyse_rows(rows, params, reg8)
        out[key] = units
        n = len(units)
        logged_vs_rec = sum(u["logged"]["top"] != u["variants"]["posterior (full)"]["top"] for u in units)
        print(f"{key}: n={n}; logged pick != reconstructed pick: {logged_vs_rec}; mixed-cluster units: "
              f"{sum(u['mixed_clusters'] > 0 for u in units)}", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "stage0_units.pkl").write_bytes(pickle.dumps(out))
    print("done")


if __name__ == "__main__":
    main()
