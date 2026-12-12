"""v8 analysis (read-only; no API calls).

    python analysis/v8_results.py parity            # plan v8a: A1-A4 (Holm per team x set) and B1-B4
    python analysis/v8_results.py heldout           # MathMage-D replayed on the earlier sets (held-out parameters)
    python analysis/v8_results.py all [--samples N]

Plan v8a (runs/live_20261018/program_v8/plan_v8a.json): MathMage-16 at its frozen mu* vs USC + program, MoA + program
and debate + program on E2 and the open roster's 2025-26 contests (A1, A2) and vs USC + program and MoA + program on E1
and the SAT-style team's 2025-26 contests (A3, A4); secondary: the partial debate (o3-mini fixed), the maximal run, the
value of showing the program.

MathMage-D held-out replays (descriptive; not part of plan v8a): MathMage-D's revision likelihood, price and cost
estimates come from runs/live_20261018/program_v8/mathmage_d_artifact.json, fitted on the fourth wave's fresh sets.
  - open roster, E2 and its 2025-26 contests: the lane artifact (its fit never saw these sets); revisions are the v8a
    debate + program round-2 calls (or, without a program answer, the original debate's round-2 calls);
  - SAT-style team, E1 and its 2025-26 contests: the 2026 team's revision likelihood transferred unchanged (the teams
    share Claude Haiku 4.5 and DeepSeek-V3; o3-mini, retired, never revises) at MathMage-16's frozen mu* (3.58);
    revisions are the v8a partial-debate round-2 calls of Haiku and DeepSeek.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "scripts"))

V8 = REPO / "runs/live_20261018/program_v8"
OUT_T = REPO / "results/tables"
SETS = {  # key: (team, package in v8a, set tag in v8a graded rows, rule_sets key)
    "E2": ("open", "lane", "E2", "E2"),
    "open1968": ("open", "lane", "open_matharena", "open1968"),
    "E1": ("sat", "main", "E1", "E1"),
    "sat216": ("sat", "main", "sat_matharena", "sat216"),
}
PLUS = {"lane": {"USC + program": "usc_p", "MoA + program": "moa_p", "debate + program": "debate_p"},
        "main": {"USC + program": "usc_p", "MoA + program": "moa_p",
                 "debate + program (o3-mini fixed)": "debate_p_partial"}}
ORIGINAL = {"USC + program": "USC", "MoA + program": "MoA", "debate + program": "debate",
            "debate + program (o3-mini fixed)": "debate"}


def _imports():
    import v6_results as V6R  # noqa: WPS433 (installs the grading guard and the cached bootstrap)
    import v7_results as V7  # noqa: WPS433
    return V6R, V7


def graded8(package, job):
    d = V8 / package / job / "graded"
    rows = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        r = json.loads(p.read_text(encoding="utf-8"))
        r["_file"] = p.name
        rows.append(r)
    return rows


def unit_of(row, correct, cost):
    return {"benchmark": row["benchmark"], "item_id": row["item_id"], "family_id": row.get("family_id", row["item_id"]),
            "seed": int(row.get("seed", 0)), "final_correct": float(correct), "cost_usd": float(cost)}


def plus_outcomes(package, job, set_tag):
    return [unit_of(r, r["final_correct"], r["resource_cost_usd"]) for r in graded8(package, job)
            if set_tag in (r.get("sets") or [])]


# ----------------------------------------------------------------------------- plan v8a
def parity(samples, registry):
    V6R, V7 = _imports()
    V4R = V6R.V4R
    from mathmage.analysis.stats import holm
    rs = V7.rule_sets(registry)
    plan = json.loads((V8 / "plan_v8a.json").read_text(encoding="utf-8"))
    out = {"plan": plan["sha256"], "sets": {}}
    for key, (team, package, tag, rs_key) in SETS.items():
        _, rows, methods = rs[rs_key]
        if key in ("E1", "sat216"):
            pass
        block = {"methods": {}, "contrasts": {}, "maximal": {}, "gain": {}, "status": {}}
        plus = {}
        for name, job in PLUS[package].items():
            units = plus_outcomes(package, job, tag)
            block["status"][name] = len(units)
            if units:
                plus[name] = units
        base = {k: methods[k] for k in ("vote", "vote + program", "weighted vote + program", "posterior", "mu*",
                                        "maximal") if methods.get(k)}
        block["methods"] = {n: V6R.summarize(v, samples) for n, v in {**base, **plus}.items()}
        n_units = len(methods["mu*"])
        primary = [n for n in plus if not n.endswith("(o3-mini fixed)")]
        for name in plus:
            c = V4R.contrast(methods["mu*"], plus[name], samples)
            (block["contrasts"] if name in primary else block.setdefault("secondary", {}))[f"mu* vs {name}"] = c
            block["maximal"][f"maximal vs {name}"] = V4R.contrast(methods["maximal"], plus[name], samples)
        keys = [k for k, c in block["contrasts"].items() if c]
        for k, adj in zip(keys, holm([block["contrasts"][k]["p"] for k in keys]) if keys else []):
            block["contrasts"][k]["holm_p"] = adj
        block["complete"] = all(block["status"].get(n, 0) == n_units for n in PLUS[package])
        out["sets"][key] = block
        print(f"[parity] {key}: " + ", ".join(f"{n} {block['status'].get(n, 0)}/{n_units}" for n in PLUS[package]), flush=True)
    return out


# ----------------------------------------------------------------------------- MathMage-D held-out replays
RUNS = REPO / "runs/live_20261018"
MM_SOURCES = {"open": [RUNS / "program_open/e2", RUNS / "program_v4/new_e2_mathmage_nov",
                       RUNS / "program_v4/new_e2_mathmage_apr"],
              "sat": [RUNS / "program_v3/e1_primary", RUNS / "program_v4/new_e1_mathmage_nov",
                      RUNS / "program_v4/new_e1_mathmage_apr"]}


def raw_records(team):
    """(item_id, seed) -> MathMage-16 agent record (full candidates and trace) with its graded fields attached."""
    index = {}
    for d in MM_SOURCES[team]:
        for fp in sorted((d / "agent").glob("*.json")):
            rec = json.loads(fp.read_text(encoding="utf-8"))
            if rec.get("condition", "full") != "full" or "meta" not in rec:
                continue
            g = json.loads((d / "graded" / fp.name).read_text(encoding="utf-8"))
            rec["_grades"], rec["_graded_anytime"] = g["candidate_grades"], g["anytime"]
            index[(rec["item_id"], int(rec.get("seed", 0)))] = rec
    return index


def _record_of(row, index):
    return index[(row["item_id"], int(row.get("seed", 0)))]


def _revisions(row, retired=("o3-mini-low",)):
    """{member index: (model_key, answer, cost, correct)} from a v8a debate row (fixed voters and the program excluded)."""
    out = {}
    for s in row["samples"]:
        if s.get("model_key") in ("program",) or s.get("program_voter") or s.get("fixed_voter"):
            continue
        if s.get("model_key") in retired:
            continue
        out[int(s["k"])] = (s["model_key"], s.get("answer") or None, float(s.get("resource_cost_usd") or 0.0),
                            bool(s.get("correct")))
    return out


def _replay_chunk(args):
    import v6_results  # noqa: F401  (installs the grading guard here: a hung comparison stops at its deadline)
    team_artifact, rows, params_dict, rev, mu, est, epsilon, mode, fmts = args
    import v8_mathmage_d as MD
    from mathmage.team.posterior import PosteriorParams
    params = PosteriorParams.from_dict(params_dict)
    rp = MD.RevisionParams(**rev)
    res = []
    for rec, revs in rows:
        r = MD.mathmage_d(rec, params, rp, mu, fmts[rec["item_id"]], revs, est, epsilon=epsilon, mode=mode)
        res.append((rec["item_id"], int(rec.get("seed", 0)), r["correct"], r["cost"], len(r["bought"])))
    return res


def heldout(samples, registry, procs=6):
    V6R, V7 = _imports()
    V4R = V6R.V4R
    art = json.loads((V8 / "mathmage_d_artifact.json").read_text(encoding="utf-8"))
    rs = V7.rule_sets(registry)
    study_art = {"open": REPO / "runs/live_20261018/program_open/offline_open/artifacts.json",
                 "sat": REPO / "runs/live_20261018/program_v3/offline_sat/artifacts.json"}
    out = {"artifact": art["sha256"], "sets": {}}
    indexes = {}
    for key, (team, package, tag, rs_key) in SETS.items():
        index = indexes.setdefault(team, raw_records(team))
        _, rows, methods = rs[rs_key]
        job = "debate_p" if package == "lane" else "debate_p_partial"
        deb = {(r["item_id"], int(r.get("seed", 0))): r for r in graded8(package, job) if tag in (r.get("sets") or [])}
        if not deb:
            print(f"[heldout] {key}: no v8a debate rows yet", flush=True)
            continue
        posterior = json.loads(study_art[team].read_text(encoding="utf-8"))
        if team == "open":
            t = art["teams"]["lane"]
            rev, mu, est = t["revision"], t["mu_D"], t["cost_estimate_usd"]
        else:                                          # transfer: the 2026 team's revision likelihood, frozen mu*
            t = art["teams"]["sat26"]
            rev, mu = t["revision"], float(posterior["mu_star"])
            est = {k: v for k, v in t["cost_estimate_usd"].items()}
        pairs = [(_record_of(row, index), _revisions(deb[(row["item_id"], int(row.get("seed", 0)))]))
                 for row in rows if (row["item_id"], int(row.get("seed", 0))) in deb]
        fmts = {rec["item_id"]: registry[rec["item_id"]].answer_format for rec, _ in pairs}
        chunks = [pairs[i::procs] for i in range(procs)]
        with ProcessPoolExecutor(max_workers=procs) as pool:
            parts = list(pool.map(_replay_chunk, [(team, c, posterior["posterior_params"], rev, mu, est, art["teams"]
                                                    ["lane" if team == "open" else "sat26"]["epsilon"], "both", fmts)
                                                   for c in chunks]))
        by = {(i, s): (c, cost, b) for part in parts for (i, s, c, cost, b) in part}
        meta = {(r["item_id"], int(r.get("seed", 0))): r for r in rows}
        units = []
        for rec, _ in pairs:
            key2 = (rec["item_id"], int(rec.get("seed", 0)))
            c, cost, b = by[key2]
            row = meta[key2]
            units.append({"benchmark": row["benchmark"], "item_id": row["item_id"],
                          "family_id": row.get("family_id", row["item_id"]), "seed": key2[1],
                          "final_correct": float(c), "cost_usd": float(cost), "revisions": b})
        plus = {n: plus_outcomes(package, j, tag) for n, j in PLUS[package].items()}
        block = {"n": len(units), "complete": len(units) == len(rows), "mu": mu, "revision": rev,
                 "revisions_per_unit": float(np.mean([u["revisions"] for u in units])),
                 "MathMage-D": V6R.summarize(units, samples), "mu*": V6R.summarize(methods["mu*"], samples),
                 "contrasts": {}}
        block["contrasts"]["MathMage-D vs mu*"] = V4R.contrast(units, methods["mu*"], samples)
        for n, v in plus.items():
            if v:
                block["contrasts"][f"MathMage-D vs {n}"] = V4R.contrast(units, v, samples)
        out["sets"][key] = block
        s = block["MathMage-D"]
        print(f"[heldout] {key}: MathMage-D {100 * s['macro']:.1f} (${s['cost']:.5f}, {block['revisions_per_unit']:.2f} "
              f"revisions/unit) n={len(units)}/{len(rows)}", flush=True)
    return out


# ----------------------------------------------------------------------------- MathMage-D on its development data
def _dev_chunk(args):
    import v6_results  # noqa: F401  (installs the grading guard here: a hung comparison stops at its deadline)
    rows, params_dict, mu, est, epsilon, mode = args
    import v8_mathmage_d as MD
    from mathmage.team.posterior import PosteriorParams
    params = PosteriorParams.from_dict(params_dict)
    out = []
    for name, rec, revs, fmt, rev in rows:
        r = MD.mathmage_d(rec, params, MD.RevisionParams(**rev), mu, fmt, revs, est, epsilon=epsilon, mode=mode)
        out.append((name, r["correct"], r["cost"], len(r["bought"])))
    return out


def dev(samples, registry, procs=6):
    """MathMage-D on the fourth wave's fresh sets, its development data (descriptive). Every problem family is scored
    with the revision parameters fitted on the other half of the families, at the frozen mu_D, exactly as the frozen
    development curve was computed; the baselines are the fourth wave's and the parity follow-up's recorded runs."""
    import zlib
    V6R, V7 = _imports()
    V4R, V5R = V6R.V4R, V6R.V5R
    import v8_fit_d as FD
    art = json.loads((V8 / "mathmage_d_artifact.json").read_text(encoding="utf-8"))
    out = {"artifact": art["sha256"], "sets": {}}
    for package, key in (("sat26", "fresh26"), ("lane", "fresh_open")):
        t = art["teams"][package]
        folds = {int(k): v for k, v in t["revision_by_fold"].items()}
        params_dict = json.loads(FD.TEAMS[package]["artifact"].read_text(encoding="utf-8"))["posterior_params"]
        units = FD.load_units(package)
        jobs = [(u["name"], u["rec"], u["revs"], u["fmt"], folds[zlib.crc32(u["family"].encode()) % 2]) for u in units]
        chunks = [jobs[i::procs] for i in range(procs)]
        with ProcessPoolExecutor(max_workers=procs) as pool:
            parts = list(pool.map(_dev_chunk, [(c, params_dict, t["mu_D"], t["cost_estimate_usd"], t["epsilon"],
                                                t["mode"]) for c in chunks if c]))
        by = {n: (c, cost, b) for part in parts for (n, c, cost, b) in part}
        md = [{"benchmark": u["benchmark"], "item_id": u["item_id"], "family_id": u["family"], "seed": u["seed"],
               "final_correct": float(by[u["name"]][0]), "cost_usd": float(by[u["name"]][1]),
               "revisions": by[u["name"]][2]} for u in units]
        team = V6R.team_methods(package, registry, samples)
        methods = team["methods"]
        plus = {"USC + program": V4R.usc_outcomes(V7.graded7(package, "fresh_usc_p")),
                "MoA + program": V5R.moa_outcomes(V7.graded7(package, "fresh_moa_p")),
                "debate + program": V4R.debate_outcomes(V7.graded7(package, "fresh_debate_p"), registry)}
        base = {k: methods[k] for k in ("vote", "vote + program", "weighted vote + program", "posterior", "mu*",
                                        "maximal", "SC", "SC@3 (GPT-5-mini)", "SC@5 (GPT-5-mini)") if methods.get(k)}
        block = {"n": len(md), "mu_D": t["mu_D"], "revisions_per_unit": float(np.mean([u["revisions"] for u in md])),
                 "knee_point": t.get("knee_point"),
                 "methods": {n: V6R.summarize(v, samples) for n, v in {**base, **plus, "MathMage-D": md}.items()},
                 "contrasts": {f"MathMage-D vs {n}": V4R.contrast(md, v, samples) for n, v in {**base, **plus}.items()
                               if n not in ("posterior",)}}
        out["sets"][key] = block
        s = block["methods"]["MathMage-D"]
        print(f"[dev] {key}: MathMage-D {100 * s['macro']:.2f} (${s['cost']:.5f}; {block['revisions_per_unit']:.2f} "
              f"revisions/unit; frozen development curve {100 * (t.get('knee_point') or {}).get('accuracy', float('nan')):.2f})",
              flush=True)
    return out


# ----------------------------------------------------------------------------- the fifth wave (plans v8b and v8c)
WAVE5_STUDY = {"sat26": ("s26", "sat26 team", "program_v6/offline_sat26/artifacts.json"),
               "lane": ("open", "open roster", "program_open/offline_open/artifacts.json")}


class Registry8:
    """Every earlier registry plus the fifth wave's (registry_v8, registry_v8c when present)."""

    def __init__(self, base):
        import pandas as pd
        from mathmage.data.registry import Registry
        self.base, self.extra = base, {}
        for name in ("registry_v8", "registry_v8c"):
            path = REPO / "data" / name / "items.parquet"
            if path.exists():
                for it in Registry.from_frame(pd.read_parquet(path)).all():
                    self.extra[it.item_id] = it

    def __getitem__(self, item_id):
        return self.extra[item_id] if item_id in self.extra else self.base[item_id]

    def __contains__(self, item_id):
        return item_id in self.extra or item_id in self.base


EXCLUDE: set = set()            # item ids dropped by the prespecified sensitivity analysis (--exclude)


def wave5_rows(package, batches=("b", "c")):
    rows = []
    for b in batches:
        d = V8 / package / f"v8{b}_fresh_mm"
        for path in sorted((d / "graded").glob("*.json")) if (d / "graded").exists() else []:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["item_id"] in EXCLUDE:
                continue
            record = json.loads((d / "agent" / path.name).read_text(encoding="utf-8"))
            row["_calls"] = [{k: c.get(k) for k in ("phase", "role", "model_key", "resource_cost_usd")}
                             for c in record.get("meta", {}).get("calls", [])]
            row["_candidates"] = [{k: c.get(k) for k in ("id", "phase", "model_key", "answer", "valid", "evidence",
                                                         "parent_id")} for c in record.get("candidates", [])]
            row["_steps"] = [{k: s.get(k) for k in ("best_candidate", "best_answer", "confidence", "chosen")}
                             for s in record.get("meta", {}).get("anytime", [])]
            row["_trace"] = [t for t in record.get("trace", []) if t.get("event") in ("policy_action", "judge", "hint",
                                                                                     "review")]
            record["_grades"], record["_graded_anytime"] = row["candidate_grades"], row["anytime"]
            row["_record"], row["_batch"] = record, b
            rows.append(row)
    return rows


def wave5_job(package, job, batches=("b", "c")):
    out = {}
    for b in batches:
        for r in graded8(package, f"v8{b}_{job}"):
            if r["item_id"] in EXCLUDE:
                continue
            out[(r["item_id"], int(r.get("seed", 0)))] = r
    return out


def _md_chunk(args):
    import v6_results  # noqa: F401  (installs the grading guard here: a hung comparison stops at its deadline)
    rows, params_dict, rev, mu, est, epsilon, mode, fmts = args
    import v8_mathmage_d as MD
    from mathmage.team.posterior import PosteriorParams
    params = PosteriorParams.from_dict(params_dict)
    rp = MD.RevisionParams(**rev)
    out = []
    for rec, revs in rows:
        r = MD.mathmage_d(rec, params, rp, mu, fmts[rec["item_id"]], revs, est, epsilon=epsilon, mode=mode)
        out.append((rec["item_id"], int(rec.get("seed", 0)), r["correct"], r["cost"], len(r["bought"])))
    return out


def md_units(rows, debate, params_dict, rev, mu, est, epsilon, mode, fmts, procs):
    pairs = [(row["_record"], _revisions(debate[(row["item_id"], int(row.get("seed", 0)))]))
             for row in rows if (row["item_id"], int(row.get("seed", 0))) in debate]
    chunks = [pairs[i::procs] for i in range(procs)]
    with ProcessPoolExecutor(max_workers=procs) as pool:
        parts = list(pool.map(_md_chunk, [(c, params_dict, rev, mu, est, epsilon, mode, fmts) for c in chunks]))
    by = {(i, s): (c, cost, b) for part in parts for (i, s, c, cost, b) in part}
    meta = {(r["item_id"], int(r.get("seed", 0))): r for r in rows}
    units = []
    for key, (c, cost, b) in by.items():
        row = meta[key]
        units.append({"benchmark": row["benchmark"], "item_id": row["item_id"],
                      "family_id": row.get("family_id", row["item_id"]), "seed": key[1], "final_correct": float(c),
                      "cost_usd": float(cost), "revisions": b})
    return units


def adaptive_debate(rows, debate, registry):
    """Debate + program that skips the revision round when the stage-0 pool (program included) is unanimous."""
    from mathmage.grading.equiv import cluster
    out = []
    for row in rows:
        key = (row["item_id"], int(row.get("seed", 0)))
        if key not in debate:
            continue
        d = debate[key]
        fmt = registry[row["item_id"]].answer_format
        pool = [c for c in row["_candidates"] if c["id"] in ("s0-0", "s0-1", "s0-2", "s0-tool")
                and c.get("valid", True) and c.get("answer") is not None]
        members = [c for c in pool if c["id"] != "s0-tool"]
        labels = cluster([c["answer"] for c in pool], fmt) if pool else []
        stage0 = float(d["resource_cost_usd"]) - float(d["new_cost_usd"])
        if len(members) == 3 and len(set(labels)) == 1:
            ok = any(row["candidate_grades"].get(c["id"], {}).get("correct") for c in pool)
            out.append(unit_of(row, ok, stage0))
        else:
            out.append(unit_of(row, d["final_correct"], d["resource_cost_usd"]))
    return out


def wave5(samples, base_registry, procs=6, batches=("b", "c")):
    V6R, _ = _imports()
    V4R = V6R.V4R

    def contrast(a, b):
        try:
            return V4R.contrast(a, b, samples)
        except ValueError:                       # too few units for a bootstrap draw (interim runs only)
            return None
    from mathmage.analysis.frontier import stop_index
    from mathmage.analysis.stats import holm
    registry = Registry8(base_registry)
    art = json.loads((V8 / "mathmage_d_artifact.json").read_text(encoding="utf-8"))
    out = {"artifact": art["sha256"], "batches": list(batches), "teams": {}}
    for package in ("sat26", "lane"):
        rows = wave5_rows(package, batches)
        if not rows:
            continue
        key, label, art_rel = WAVE5_STUDY[package]
        artifact = json.loads((REPO / "runs/live_20261018" / art_rel).read_text(encoding="utf-8"))
        study = V6R.SAT26 if package == "sat26" else V6R.OPEN
        methods = V4R.mathmage_methods(rows, study, artifact, registry)
        t = art["teams"][package]
        debate = wave5_job(package, "debate_p", batches)
        fmts = {r["item_id"]: registry[r["item_id"]].answer_format for r in rows}
        md = md_units(rows, debate, artifact["posterior_params"], t["revision"], t["mu_D"], t["cost_estimate_usd"],
                      t["epsilon"], t["mode"], fmts, procs)
        base = {k: methods[k] for k in ("vote", "vote + program", "weighted vote + program", "posterior", "mu*",
                                        "maximal", "oracle (final pool)") if methods.get(k)}
        mu_d_rows = [unit_of(r, r["anytime"][stop_index(r["anytime"], t["mu_D"])]["correct"],
                             r["anytime"][stop_index(r["anytime"], t["mu_D"])]["cost_usd"]) for r in rows]
        plus = {"USC + program": [unit_of(r, r["final_correct"], r["resource_cost_usd"]) for r in wave5_job(package, "usc_p", batches).values()],
                "MoA + program": [unit_of(r, r["final_correct"], r["resource_cost_usd"]) for r in wave5_job(package, "moa_p", batches).values()],
                "debate + program": [unit_of(r, r["final_correct"], r["resource_cost_usd"]) for r in debate.values()],
                "adaptive debate + program": adaptive_debate(rows, debate, registry)}
        if package == "sat26":
            sc = list(wave5_job(package, "sc_best", batches).values())
            strongest = {"SC@5 (GPT-5-mini)": [unit_of(r, r["final_correct"], r["resource_cost_usd"]) for r in sc]}
            if sc:
                strongest.update({f"SC@{k} (GPT-5-mini)": v for k, v in V4R.sc_outcomes(sc, registry, [3]).items()})
            primary_sc = "SC@5 (GPT-5-mini)"
        else:
            pooled = V4R.pooled_sc(rows, registry, [5])
            strongest = {"SC@5 (pooled seeds)": pooled[5]}
            primary_sc = "SC@5 (pooled seeds)"
        ablations = {}
        for name, kw in (("MathMage-D, single revisions only", {"mode": "single"}), ("MathMage-D at mu = 0", {"mu": 0.0}),
                         ("MathMage-D, revisions as independent responses",
                          {"rev": {"d_plus": 0.0, "d_minus": 0.0,
                                   "k_echo": float(artifact["posterior_params"]["kappa"])}})):
            ablations[name] = md_units(rows, debate, artifact["posterior_params"], kw.get("rev", t["revision"]),
                                       kw.get("mu", t["mu_D"]), t["cost_estimate_usd"], t["epsilon"],
                                       kw.get("mode", t["mode"]), fmts, procs)
        allm = {**base, "MathMage-16 at mu_D": mu_d_rows, **strongest, **plus, "MathMage-D": md, **ablations}
        def safe_summary(v):
            try:
                return V6R.summarize(v, samples)
            except ValueError:                   # too few units for a bootstrap draw (interim runs only)
                return None
        summaries = {n: safe_summary(v) for n, v in allm.items() if v}
        block = {"n_units": len(rows), "n_problems": len({r["item_id"] for r in rows}), "mu_D": t["mu_D"],
                 "revisions_per_unit": float(np.mean([u["revisions"] for u in md])) if md else None,
                 "methods": {n: s for n, s in summaries.items() if s is not None},
                 "primary": {}, "secondary_mm16": {}, "secondary": {}}
        primary = {"vote": base["vote"], primary_sc: strongest[primary_sc], "USC + program": plus["USC + program"],
                   "MoA + program": plus["MoA + program"], "debate + program": plus["debate + program"]}
        for name, v in primary.items():
            block["primary"][f"MathMage-D vs {name}"] = contrast(md, v)
            block["secondary_mm16"][f"mu* vs {name}"] = contrast(methods["mu*"], v)
        for fam in ("primary", "secondary_mm16"):
            keys = [k for k, c in block[fam].items() if c]
            for k, adj in zip(keys, holm([block[fam][k]["p"] for k in keys]) if keys else []):
                block[fam][k]["holm_p"] = adj
        block["secondary"]["MathMage-D vs mu*"] = contrast(md, methods["mu*"])
        block["secondary"]["MathMage-D vs MathMage-16 at mu_D"] = contrast(md, mu_d_rows)
        block["secondary"]["MathMage-D vs adaptive debate + program"] = contrast(md, plus["adaptive debate + program"])
        for name, v in ablations.items():
            block["secondary"][f"MathMage-D vs {name}"] = contrast(md, v)
        # E5 (descriptive): pooled with the fourth wave's fresh sets, MathMage-D's development data (cross-fitted units
        # from analysis/v8_md_sets.py), against debate + program on the same units
        dev_path = OUT_T / "v8_md_units.json"
        if dev_path.exists():
            import v7_results as V7R
            dev_md = json.loads(dev_path.read_text(encoding="utf-8")).get("fresh26" if package == "sat26" else "fresh_open")
            dev_deb = V4R.debate_outcomes(V7R.graded7(package, "fresh_debate_p"), registry)
            if dev_md and dev_deb:
                pooled_md, pooled_deb = dev_md + md, dev_deb + plus["debate + program"]
                block["E5"] = {"MathMage-D": safe_summary(pooled_md), "debate + program": safe_summary(pooled_deb),
                               "MathMage-D vs debate + program": contrast(pooled_md, pooled_deb),
                               "n_units": len(pooled_md)}
        # E3 (descriptive): MathMage-D's price curve, one replay per price, read at each baseline's mean cost (the
        # costliest price point that does not exceed it; a baseline cheaper than every point is marked unreachable)
        grid = sorted({float(c["mu"]) for c in t.get("development_curve", [])} | {float(t["mu_D"])} |
                      ({50.0, 100.0, 1000.0} if package == "sat26" else {1000.0, 5000.0}))
        curve = []
        for mu in grid:
            u = md if abs(mu - float(t["mu_D"])) < 1e-12 else md_units(
                rows, debate, artifact["posterior_params"], t["revision"], mu, t["cost_estimate_usd"], t["epsilon"],
                t["mode"], fmts, procs)
            curve.append({"mu": mu, "units": u, "cost": float(np.mean([x["cost_usd"] for x in u]))})
        e3 = {"curve": [{"mu": c["mu"], "cost": c["cost"], "summary": safe_summary(c["units"])} for c in curve],
              "matched": {}}
        for name, v in {**{k: base[k] for k in ("vote",) if k in base}, **strongest, **plus}.items():
            if not v:
                continue
            target = float(np.mean([x["cost_usd"] for x in v]))
            ok = [c for c in curve if c["cost"] <= target + 1e-12]
            if not ok:
                e3["matched"][name] = {"baseline_cost": target, "reachable": False}
                continue
            c = max(ok, key=lambda c: c["cost"])
            e3["matched"][name] = {"baseline_cost": target, "reachable": True, "mu": c["mu"], "cost": c["cost"],
                                   "contrast": contrast(c["units"], v)}
        block["E3"] = e3
        # per-unit outcomes, for the decomposition and the figures
        units_dir = OUT_T / "v8_wave5_units"
        units_dir.mkdir(parents=True, exist_ok=True)
        (units_dir / f"{package}_{''.join(batches)}.json").write_text(json.dumps(to_jsonable(
            {"MathMage-D": md, **{k: v for k, v in plus.items()}, "mu*": methods["mu*"]})), encoding="utf-8")
        out["teams"][package] = block
        s = block["methods"]["MathMage-D"]
        print(f"[wave5] {package}: n={len(rows)} MathMage-D {100 * s['macro']:.1f} (${s['cost']:.5f})", flush=True)
    return out


# ----------------------------------------------------------------------------- output
def fmt(c):
    if not c:
        return "-"
    holm = f", Holm p={c['holm_p']:.3f}" if "holm_p" in c else ""
    return f"{100 * c['estimate']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}] (p={c['p']:.3f}{holm}; n={c['n']})"


def write(out):
    lines = ["# v8 results", ""]
    if "parity" in out:
        lines += [f"## Plan v8a (sha {out['parity']['plan'][:12]}): parity on the earlier sets", ""]
        for key, b in out["parity"]["sets"].items():
            lines += [f"### {key} (complete: {b['complete']}; graded: {b['status']})", "",
                      "| Method | Accuracy | Cost/problem |", "|---|---|---|"]
            lines += [f"| {n} | {100 * s['macro']:.1f} [{100 * s['low']:.1f}, {100 * s['high']:.1f}] | ${s['cost']:.5f} |"
                      for n, s in b["methods"].items()]
            lines += [""] + [f"- {k}: {fmt(c)}" for k, c in b["contrasts"].items()]
            lines += [f"- {k}: {fmt(c)}" for k, c in b.get("secondary", {}).items()]
            lines += [f"- {k}: {fmt(c)}" for k, c in b["maximal"].items()] + [""]
    if "heldout" in out:
        lines += [f"## MathMage-D held-out replays (artifact {out['heldout']['artifact'][:12]})", ""]
        for key, b in out["heldout"]["sets"].items():
            s = b["MathMage-D"]
            lines += [f"### {key}: MathMage-D {100 * s['macro']:.1f} [{100 * s['low']:.1f}, {100 * s['high']:.1f}] at "
                      f"${s['cost']:.5f}; mu={b['mu']}; {b['revisions_per_unit']:.2f} revisions/unit; n={b['n']} "
                      f"(complete: {b['complete']})", ""]
            lines += [f"- {k}: {fmt(c)}" for k, c in b["contrasts"].items()] + [""]
    if "dev" in out:
        lines += [f"## MathMage-D on its development data (cross-fitted; artifact {out['dev']['artifact'][:12]})", ""]
        for key, b in out["dev"]["sets"].items():
            lines += [f"### {key}: n={b['n']}; mu_D={b['mu_D']}; {b['revisions_per_unit']:.2f} revisions/unit", "",
                      "| Method | Accuracy | Cost/problem |", "|---|---|---|"]
            lines += [f"| {n} | {100 * s['macro']:.1f} [{100 * s['low']:.1f}, {100 * s['high']:.1f}] | ${s['cost']:.5f} |"
                      for n, s in b["methods"].items()]
            lines += [""] + [f"- {k}: {fmt(c)}" for k, c in b["contrasts"].items()] + [""]
    for key in sorted(k for k in out if k.startswith("wave5")):
        w = out[key]
        lines += [f"## Fifth wave ({key}; batches {w['batches']}; artifact {w['artifact'][:12]})", ""]
        for package, b in w["teams"].items():
            lines += [f"### {package}: {b['n_problems']} problems, {b['n_units']} units; mu_D={b['mu_D']}; "
                      f"{b['revisions_per_unit']:.2f} revisions/unit", "",
                      "| Method | Accuracy | Cost/problem |", "|---|---|---|"]
            lines += [f"| {n} | {100 * s['macro']:.1f} [{100 * s['low']:.1f}, {100 * s['high']:.1f}] | ${s['cost']:.5f} |"
                      for n, s in b["methods"].items()]
            lines += ["", "Primary (Holm across five):"] + [f"- {k}: {fmt(c)}" for k, c in b["primary"].items()]
            lines += ["", "MathMage-16 (separate Holm family):"] + [f"- {k}: {fmt(c)}" for k, c in b["secondary_mm16"].items()]
            lines += ["", "Secondary:"] + [f"- {k}: {fmt(c)}" for k, c in b["secondary"].items()] + [""]
            if b.get("E5"):
                e5 = b["E5"]
                lines += [f"E5 (pooled with the fourth wave, {e5['n_units']} units): MathMage-D vs debate + program "
                          f"{fmt(e5.get('MathMage-D vs debate + program'))}", ""]
            if b.get("E3"):
                lines += ["E3 (price curve read at each baseline's cost):"]
                for name, mt in b["E3"]["matched"].items():
                    lines.append(f"- {name}: baseline ${mt['baseline_cost']:.5f}; " + (
                        f"mu={mt['mu']} at ${mt['cost']:.5f}: {fmt(mt.get('contrast'))}" if mt["reachable"]
                        else "no price point is as cheap"))
                lines.append("")
    (OUT_T / "v8_results.md").write_text("\n".join(lines), encoding="utf-8")


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["parity", "heldout", "dev", "wave5", "all"])
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--procs", type=int, default=6)
    parser.add_argument("--batches", default="b,c", help="fifth-wave batches to pool (b, c)")
    parser.add_argument("--exclude", default="", help="comma-separated item ids to drop (sensitivity analysis)")
    args = parser.parse_args()
    V6R, _ = _imports()
    registry = V6R.Registry6()
    path = OUT_T / "v8_results.json"
    new = {}
    if args.command in ("parity", "all"):
        new["parity"] = parity(args.samples, registry)
    if args.command in ("heldout", "all"):
        new["heldout"] = heldout(args.samples, registry, args.procs)
    if args.command in ("dev", "all"):
        new["dev"] = dev(args.samples, registry, args.procs)
    if args.command in ("wave5", "all"):
        batches = tuple(args.batches.split(","))
        EXCLUDE.update(x for x in args.exclude.split(",") if x)
        key = ("wave5" if batches == ("b", "c") else "wave5_" + "".join(batches)) + ("_sensitivity" if EXCLUDE else "")
        new[key] = wave5(args.samples, registry, args.procs, batches)
        if EXCLUDE:
            new[key]["excluded"] = sorted(EXCLUDE)
    OUT_T.mkdir(parents=True, exist_ok=True)
    # Re-read at write time and replace only the keys computed here, so concurrent commands never drop each other's.
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out.update(to_jsonable(new))
    path.write_text(json.dumps(to_jsonable(out), indent=1), encoding="utf-8")
    write(out)
    print((OUT_T / "v8_results.md").read_text(encoding="utf-8")[:6000])


if __name__ == "__main__":
    main()
