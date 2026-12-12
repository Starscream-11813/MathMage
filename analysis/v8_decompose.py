"""Post hoc mechanism analysis (no API calls): the same peer revisions, counted or weighed.

    python analysis/v8_decompose.py [--samples 2000] [--procs 4] [--batches b,c]

For every unit with a recorded debate + program round it decodes one identical body of evidence -- the members'
stage-0 answers, the program's answer and every member's recorded round-2 revision -- in three ways:
  count          debate + program's plurality over the revisions and the program (ties at random): the baseline;
  weigh, indep.  the frozen team posterior with each revision scored as an independent response by a new author of the
                 same ability (d+ = d- = 0, k_echo = kappa);
  weigh, echo    the echo-aware posterior with the team's revision likelihood (MathMage-D's update, no purchases).
None of the three reads a certificate check, so all three read exactly the calls debate + program paid for, at its
cost. "weigh, echo + checks" adds MathMage's stage-0 certificate checks (MathMage's own stage-0 evidence).

Sets: the fourth wave's fresh sets (MathMage-D's development data; each problem family scored with the revision
parameters fitted on the other half, as in the frozen development curve), the four earlier sets (held-out: the open
roster's frozen artifact; the SAT-style team the 2026 team's revision parameters, transferred) and the fifth wave
(the frozen artifact). Contrasts are paired macro differences with the family-clustered bootstrap of the paper
(crossed with seeds); they are descriptive and were not prespecified.

Outputs results/tables/v8_decompose.{json,md}.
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
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "scripts"))

RUNS = REPO / "runs/live_20261018"
V8 = RUNS / "program_v8"
OUT_T = REPO / "results/tables"
POSTERIOR = {"sat26": RUNS / "program_v6/offline_sat26/artifacts.json",
             "lane": RUNS / "program_open/offline_open/artifacts.json",
             "sat": RUNS / "program_v3/offline_sat/artifacts.json"}
DEV = {"sat26": (RUNS / "program_v6/sat26/fresh_mm", RUNS / "program_v7/sat26/fresh_debate_p"),
       "lane": (RUNS / "program_v6/lane/fresh_mm", RUNS / "program_v7/lane/fresh_debate_p")}
HELDOUT = {"E2": ("open", "lane", "E2", "debate_p"), "open1968": ("open", "lane", "open_matharena", "debate_p"),
           "E1": ("sat", "main", "E1", "debate_p_partial"), "sat216": ("sat", "main", "sat_matharena", "debate_p_partial")}
VARIANTS = ("count", "weigh, indep.", "weigh, echo", "weigh, echo + checks")


def _revs(row, retired=("o3-mini-low",)):
    out = {}
    for s in row["samples"]:
        if s.get("model_key") == "program" or s.get("program_voter") or s.get("fixed_voter"):
            continue
        if s.get("model_key") in retired:
            continue
        out[int(s["k"])] = (s["model_key"], s.get("answer") or None, float(s.get("resource_cost_usd") or 0.0),
                            bool(s.get("correct")))
    return out


def _decode_chunk(args):
    import v6_results  # noqa: F401  (installs the grading guard here: a hung comparison stops at its deadline)
    posterior_path, jobs = args
    import v4_results as V4R
    import v8_mathmage_d as MD
    from mathmage.team.posterior import PosteriorParams
    params = PosteriorParams.from_dict(json.loads(Path(posterior_path).read_text(encoding="utf-8"))["posterior_params"])
    indep = MD.RevisionParams(d_plus=0.0, d_minus=0.0, k_echo=float(params.kappa))
    out = []
    for key, rec, revisions, fmt, rev_dict, deb_samples in jobs:
        rev = MD.RevisionParams(**rev_dict)
        extra = [(revisions[i][0], revisions[i][1]) for i in sorted(revisions)]
        s = MD.state_at(rec, params, 0, fmt, extra)
        obs = s["obs"] + [MD.RevObs(a, lab, s["shown"]) for (a, _), lab in zip(extra, s["rev_labels"])]
        right = set()
        grades = rec.get("_grades") or {}
        for c, lab in zip(s["pool"], s["labels"]):
            if grades.get(c["id"], {}).get("correct"):
                right.add(lab)
        for i, lab in zip(sorted(revisions), s["rev_labels"]):
            if lab >= 0 and revisions[i][3]:
                right.add(lab)
        res = {}
        for name, rp, ev in (("weigh, indep.", indep, []), ("weigh, echo", rev, []),
                             ("weigh, echo + checks", rev, s["evidence"])):
            r = MD.EchoPosterior(params, rp).compute(obs, ev, s["C"], selectable=s["selectable"])
            res[name] = float(r.best in right)
        answers = [x.get("answer") or None for x in deb_samples]
        res["count (recomputed)"] = V4R.plurality(answers, [bool(x.get("correct")) for x in deb_samples], fmt)
        res["checks"] = sum(1 for e in s["evidence"] if e.kind in ("check_failed", "check_passed"))
        out.append((key, res))
    return out


def _run(jobs, posterior_path, procs):
    chunks = [jobs[i::procs] for i in range(procs)]
    with ProcessPoolExecutor(max_workers=procs) as pool:
        parts = list(pool.map(_decode_chunk, [(str(posterior_path), c) for c in chunks if c]))
    return {k: v for part in parts for k, v in part}


def _unit(meta, correct, cost):
    return {"benchmark": meta["benchmark"], "item_id": meta["item_id"],
            "family_id": meta.get("family_id", meta["item_id"]), "seed": int(meta.get("seed", 0)),
            "final_correct": float(correct), "cost_usd": float(cost)}


def dev_sets(registry, art, procs):
    import v4_results as V4R
    out = {}
    for team, (mm, dp) in DEV.items():
        t = art["teams"][team]
        folds = {int(k): v for k, v in t["revision_by_fold"].items()}
        jobs, meta = [], {}
        for fp in sorted((mm / "agent").glob("*.json")):
            dpp = dp / "graded" / fp.name
            if not dpp.exists():
                continue
            rec = json.loads(fp.read_text(encoding="utf-8"))
            g = json.loads((mm / "graded" / fp.name).read_text(encoding="utf-8"))
            rec["_grades"], rec["_graded_anytime"] = g["candidate_grades"], g["anytime"]
            d = json.loads(dpp.read_text(encoding="utf-8"))
            fam = g.get("family_id", rec["item_id"])
            key = (rec["item_id"], int(g.get("seed", 0)))
            fmt = registry[rec["item_id"]].answer_format
            revisions = {int(s["k"]): (s["model_key"], s["answer"] or None, float(s["resource_cost_usd"]),
                                       bool(s["correct"])) for s in d["samples"] if s["model_key"] != "program"}
            jobs.append((key, rec, revisions, fmt, folds[zlib.crc32(fam.encode()) % 2], d["samples"]))
            meta[key] = {**g, "_debate": d, "_count": V4R.plurality([s["answer"] or None for s in d["samples"]],
                                                                    [bool(s["correct"]) for s in d["samples"]], fmt)}
        res = _run(jobs, POSTERIOR[team], procs)
        out[f"dev:{team}"] = (meta, res)
        print(f"[decompose] dev {team}: {len(res)} units", flush=True)
    return out


def heldout_sets(registry, art, procs):
    import v8_results as R
    out = {}
    index = {}
    for key, (team, package, tag, job) in HELDOUT.items():
        idx = index.setdefault(team, R.raw_records(team))
        t = art["teams"]["lane" if team == "open" else "sat26"]
        posterior = POSTERIOR["lane" if team == "open" else "sat"]
        jobs, meta = [], {}
        for d in R.graded8(package, job):
            if tag not in (d.get("sets") or []):
                continue
            k = (d["item_id"], int(d.get("seed", 0)))
            if k not in idx:
                continue
            fmt = registry[d["item_id"]].answer_format
            jobs.append((k, idx[k], _revs(d), fmt, t["revision"], d["samples"]))
            meta[k] = {**d, "_debate": d, "_count": d["final_correct"]}
        res = _run(jobs, posterior, procs)
        out[f"heldout:{key}"] = (meta, res)
        print(f"[decompose] held-out {key}: {len(res)} units", flush=True)
    return out


def wave5_sets(registry, art, procs, batches):
    import v8_results as R
    out = {}
    reg8 = R.Registry8(registry)
    for package in ("sat26", "lane"):
        rows = R.wave5_rows(package, batches)
        debate = R.wave5_job(package, "debate_p", batches)
        t = art["teams"][package]
        jobs, meta = [], {}
        for row in rows:
            k = (row["item_id"], int(row.get("seed", 0)))
            if k not in debate:
                continue
            d = debate[k]
            fmt = reg8[row["item_id"]].answer_format
            jobs.append((k, row["_record"], _revs(d), fmt, t["revision"], d["samples"]))
            meta[k] = {**{x: row[x] for x in ("benchmark", "item_id", "seed") if x in row},
                       "family_id": row.get("family_id", row["item_id"]), "_debate": d, "_count": d["final_correct"]}
        if not jobs:
            continue
        res = _run(jobs, POSTERIOR[package], procs)
        out[f"wave5:{package}"] = (meta, res)
        print(f"[decompose] fifth wave {package}: {len(res)} units", flush=True)
    return out


def analyse(sets, samples):
    import v4_results as V4R
    import v6_results as V6R

    def safe(f, *a):
        try:
            return f(*a)
        except ValueError:
            return None
    report = {}
    pooled = {v: [] for v in VARIANTS}
    for name, (meta, res) in sets.items():
        units = {v: [] for v in VARIANTS}
        agree, n_checks = [], 0
        for k, r in res.items():
            m = meta[k]
            cost = float(m["_debate"]["resource_cost_usd"])
            units["count"].append(_unit(m, m["_count"], cost))
            for v in VARIANTS[1:]:
                units[v].append(_unit(m, r[v], cost))
            agree.append(abs(float(m["_count"]) - float(r["count (recomputed)"])) < 1e-9)
            n_checks += r["checks"] > 0
        block = {"n": len(res), "count_recomputed_matches": float(np.mean(agree)) if agree else None,
                 "units_with_checks": n_checks,
                 "methods": {v: safe(V6R.summarize, units[v], samples) for v in VARIANTS},
                 "contrasts": {"weigh, echo vs count": safe(V4R.contrast, units["weigh, echo"], units["count"], samples),
                               "weigh, indep. vs count": safe(V4R.contrast, units["weigh, indep."], units["count"],
                                                              samples),
                               "weigh, echo vs weigh, indep.": safe(V4R.contrast, units["weigh, echo"],
                                                                    units["weigh, indep."], samples),
                               "weigh, echo + checks vs count": safe(V4R.contrast, units["weigh, echo + checks"],
                                                                     units["count"], samples)}}
        report[name] = block
        if not name.startswith("dev:"):
            tag = name.split(":")[1]
            team = {"E2": "open", "open1968": "open", "E1": "sat", "sat216": "sat", "sat26": "sat26",
                    "lane": "lane"}[tag]
            for v in VARIANTS:
                for u in units[v]:
                    # item_id is tagged too: V4R.contrast pairs units on (item_id, seed), and the teams share items
                    # (both fifth-wave teams, and E1/E2 and the two MathArena sets, at seed 0)
                    pooled[v].append({**u, "benchmark": f"{team}|{u['benchmark']}", "item_id": f"{team}|{u['item_id']}",
                                      "family_id": f"{team}|{u['family_id']}", "_key": (team, u["item_id"], u["seed"])})
        e = block["contrasts"]["weigh, echo vs count"]
        if e:
            print(f"[decompose] {name}: echo - count {100 * e['estimate']:+.1f} [{100 * e['low']:+.1f}, "
                  f"{100 * e['high']:+.1f}] p={e['p']:.3f}", flush=True)
    # pooled over every non-development unit (shared units of E2 and open1968, or E1 and sat216, enter once)
    dedup = {}
    for v in VARIANTS:
        seen, rows = set(), []
        for u in pooled[v]:
            if u["_key"] in seen:
                continue
            seen.add(u["_key"])
            rows.append({k: x for k, x in u.items() if k != "_key"})
        dedup[v] = rows
    if dedup["count"]:
        report["pooled (held-out + fifth wave)"] = {
            "n": len(dedup["count"]),
            "methods": {v: safe(V6R.summarize, dedup[v], samples) for v in VARIANTS},
            "contrasts": {"weigh, echo vs count": safe(V4R.contrast, dedup["weigh, echo"], dedup["count"], samples),
                          "weigh, indep. vs count": safe(V4R.contrast, dedup["weigh, indep."], dedup["count"], samples),
                          "weigh, echo vs weigh, indep.": safe(V4R.contrast, dedup["weigh, echo"],
                                                               dedup["weigh, indep."], samples)}}
    return report


def fmt(c):
    if not c:
        return "-"
    return f"{100 * c['estimate']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}] (p={c['p']:.3f}; n={c['n']})"


def write(report, batches):
    lines = ["# The same revisions, counted or weighed (post hoc; analysis/v8_decompose.py)", "",
             "Every variant reads the same calls (members' stage-0 answers, the program, every recorded round-2 "
             "revision) at debate + program's cost; '+ checks' adds MathMage's stage-0 certificate checks. "
             f"Fifth-wave batches: {','.join(batches)}.", ""]
    for name, b in report.items():
        lines += [f"## {name} (n = {b['n']}" + (f"; recomputed plurality matches the recorded one on "
                                                 f"{100 * b['count_recomputed_matches']:.1f}% of units"
                                                 if b.get("count_recomputed_matches") is not None else "") + ")", "",
                  "| Decision rule | Accuracy | Cost/problem |", "|---|---|---|"]
        for v, s in b["methods"].items():
            if s:
                lines.append(f"| {v} | {100 * s['macro']:.1f} [{100 * s['low']:.1f}, {100 * s['high']:.1f}] | "
                             f"${s['cost']:.5f} |")
        lines += [""] + [f"- {k}: {fmt(c)}" for k, c in b["contrasts"].items()] + [""]
    (OUT_T / "v8_decompose.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--batches", default="b,c")
    ap.add_argument("--only", default="dev,heldout,wave5")
    ap.add_argument("--cache", default=None, help="pickle of the decoded sets: read if present, else written")
    args = ap.parse_args()
    import pickle
    import v6_results as V6R
    registry = V6R.Registry6()
    art = json.loads((V8 / "mathmage_d_artifact.json").read_text(encoding="utf-8"))
    batches = tuple(args.batches.split(","))
    sets = {}
    only = set(args.only.split(","))
    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        sets = pickle.loads(cache.read_bytes())
        print(f"[decompose] decoded sets read from {cache}: {', '.join(sets)}", flush=True)
    else:
        if "dev" in only:
            sets.update(dev_sets(registry, art, args.procs))
        if "heldout" in only:
            sets.update(heldout_sets(registry, art, args.procs))
        if "wave5" in only:
            sets.update(wave5_sets(registry, art, args.procs, batches))
        if cache:
            cache.write_bytes(pickle.dumps(sets))
    report = analyse(sets, args.samples)
    OUT_T.mkdir(parents=True, exist_ok=True)

    def js(x):
        if isinstance(x, dict):
            return {str(k): js(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [js(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    (OUT_T / "v8_decompose.json").write_text(json.dumps(js({"batches": list(batches), "artifact": art["sha256"],
                                                             "report": report}), indent=1), encoding="utf-8")
    write(report, batches)
    print((OUT_T / "v8_decompose.md").read_text(encoding="utf-8")[:5000])


if __name__ == "__main__":
    main()
