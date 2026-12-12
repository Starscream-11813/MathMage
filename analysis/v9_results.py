"""v9 analysis (read-only; no API calls): plan v9b's families L (literature baselines) and Z (the ZPD ladder), and
the descriptive extras. (The effort controls and MathMage-H were left out of plan v9b on
2026-11-19.)

    python analysis/run_audited.py analysis/v9_results.py --package sat26 [--samples 2000] [--procs 6]

Plan v9b (runs/live_20261018/program_v9/plan_v9b.json). MathMage-D's per-unit outcomes on the fifth wave are the
audited replay written by analysis/v8_results.py (results/tables/v8_wave5_units/<package>_bc.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "scripts"))

RUNS = REPO / "runs/live_20261018"
V9 = RUNS / "program_v9"
OUT_T = REPO / "results/tables"
SUBSETS, K = 300, 5
LIT = {  # family L, in table order: name -> (job, extractor key)
    "ReConcile + program": ("v9b_reconcile_p", None),
    "Debate + program, 2 rounds": ("v9b_debate_p3", "2"),
    "Debate + program, 3 rounds": ("v9b_debate_p3", "3"),
    "Xolver + program": ("v9b_xolver_p", None),
    "Self-Refine": ("v9b_self_refine", None),
    "Dynamic Cheatsheet": ("v9b_dc_cu", None),
    "Self-MoA": ("v9b_self_moa", None),
    "CISC": ("v9b_cisc", None),
    "PoT self-consistency": ("v9b_pot", None),
}


def _imports():
    import v6_results as V6R  # noqa: WPS433 (the grading guard and the cached bootstrap)
    import v8_results as V8R  # noqa: WPS433
    return V6R, V8R


def graded9(package, job):
    d = V9 / package / job / "graded"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))] if d.exists() else []


def unit_of(row, correct, cost):
    return {"benchmark": row["benchmark"], "item_id": row["item_id"], "family_id": row.get("family_id", row["item_id"]),
            "seed": int(row.get("seed", 0)), "final_correct": float(correct), "cost_usd": float(cost)}


# ----------------------------------------------------------------------------- self-consistency-based estimators
def cisc_value(answers, correct, conf, labels, T):
    index = [i for i in range(len(answers)) if answers[i]]
    if not index:
        return 0.0
    c = np.array([conf[i] if conf[i] is not None else 0.0 for i in index], dtype=float) / T
    w = np.exp(c - c.max())
    score = defaultdict(float)
    for i, wi in zip(index, w):
        score[labels[i]] += wi
    best = max(score.values())
    tops = [lab for lab, v in score.items() if v >= best * (1 - 1e-12)]
    right = {labels[i] for i in index if correct[i]}
    return sum(lab in right for lab in tops) / len(tops)


def plural_value(answers, correct, labels):
    index = [i for i in range(len(answers)) if answers[i]]
    if not index:
        return 0.0
    counts = Counter(labels[i] for i in index)
    best = max(counts.values())
    tops = [lab for lab, n in counts.items() if n == best]
    right = {labels[i] for i in index if correct[i]}
    return sum(lab in right for lab in tops) / len(tops)


def _rng(*key):
    from mathmage.experiments.artifacts import digest
    return np.random.default_rng(int(digest(list(key))[:8], 16))


def cisc_units(package, registry, T, sc_rows=None, mm_rows=None):
    """CISC per unit. 2026 team: the unit's SC@5 with its confidences; open roster: the problem's 24 pooled samples,
    averaged over 300 random five-sample subsets (every seed of a problem gets the problem's value, as pooled SC)."""
    from mathmage.grading.equiv import cluster
    rows = graded9(package, "v9b_cisc")
    out = []
    if package == "sat26":
        sc = {(r["item_id"], int(r.get("seed", 0))): r for r in sc_rows}
        for r in rows:
            s = r["samples"]
            fmt = registry[r["item_id"]].answer_format
            answers = [x["answer"] for x in s]
            idx = [i for i, a in enumerate(answers) if a]
            labels = dict(zip(idx, cluster([answers[i] for i in idx], fmt))) if idx else {}
            value = cisc_value(answers, [bool(x["correct"]) for x in s], [x["confidence"] for x in s], labels, T)
            base = sc[(r["item_id"], int(r.get("seed", 0)))]
            out.append(unit_of(r, value, float(base["resource_cost_usd"]) + float(r["resource_cost_usd"])))
        return out
    by = defaultdict(list)
    for r in rows:
        by[r["item_id"]].append(r)
    stage0_cost = {}
    for m in mm_rows:
        costs = [float(c["resource_cost_usd"] or 0) for c in m["_calls"] if c["phase"] == "stage0"]
        stage0_cost.setdefault(m["item_id"], []).extend(costs)
    for item_id, item_rows in by.items():
        item_rows.sort(key=lambda r: int(r["seed"]))
        samples = [x for r in item_rows for x in r["samples"]]
        fmt = registry[item_id].answer_format
        answers = [x["answer"] for x in samples]
        idx = [i for i, a in enumerate(answers) if a]
        labels = dict(zip(idx, cluster([answers[i] for i in idx], fmt))) if idx else {}
        correct = [bool(x["correct"]) for x in samples]
        conf = [x["confidence"] for x in samples]
        rng = _rng("cisc5", item_id)
        values = []
        for _ in range(SUBSETS):
            s = rng.choice(len(samples), K, replace=False)
            values.append(cisc_value([answers[i] for i in s], [correct[i] for i in s], [conf[i] for i in s],
                                     {j: labels[i] for j, i in enumerate(s) if i in labels}, T))
        conf_calls = sum(float(r["resource_cost_usd"]) for r in item_rows) / max(1, sum(bool(a) for a in answers))
        cost = K * (float(np.mean(stage0_cost[item_id])) + conf_calls)
        out += [unit_of(r, float(np.mean(values)), cost) for r in item_rows]
    return out


def pot_units(package, registry, mm_rows):
    """PoT self-consistency. 2026 team: its v9b_pot rows; open roster: the eight seeds' recorded programs pooled
    (expected plurality over 300 random five-program subsets)."""
    from mathmage.grading.equiv import cluster
    if package == "sat26":
        return [unit_of(r, r["final_correct"], r["resource_cost_usd"]) for r in graded9(package, "v9b_pot")]
    by = defaultdict(list)
    for m in mm_rows:
        by[m["item_id"]].append(m)
    out = []
    for item_id, rows in by.items():
        fmt = registry[item_id].answer_format
        programs = []
        for m in sorted(rows, key=lambda r: int(r.get("seed", 0))):
            c = next((c for c in m["_candidates"] if c["id"] == "s0-tool"), None)
            ok = c is not None and c.get("valid", True) and c.get("answer") is not None
            programs.append({"answer": c["answer"] if ok else None,
                             "correct": bool(ok and m["candidate_grades"].get("s0-tool", {}).get("correct")),
                             "cost": sum(float(x["resource_cost_usd"] or 0) for x in m["_calls"]
                                         if x["phase"] == "verify_forward")})
        answers = [p["answer"] for p in programs]
        idx = [i for i, a in enumerate(answers) if a]
        labels = dict(zip(idx, cluster([answers[i] for i in idx], fmt))) if idx else {}
        rng = _rng("pot5", item_id)
        values = []
        for _ in range(SUBSETS):
            s = rng.choice(len(programs), K, replace=False)
            values.append(plural_value([answers[i] for i in s], [programs[i]["correct"] for i in s],
                                       {j: labels[i] for j, i in enumerate(s) if i in labels}))
        cost = K * float(np.mean([p["cost"] for p in programs]))
        out += [unit_of(m, float(np.mean(values)), cost) for m in rows]
    return out


# ----------------------------------------------------------------------------- ZPD ladder
ARMS = ("Z0", "Z1", "Z2", "Z3")


def zpd_rows(package, debate):
    out = []
    for r in graded9(package, "v9b_zpd"):
        key = (r["item_id"], int(r.get("seed", 0)))
        z4 = None
        if key in debate:
            s = next((s for s in debate[key]["samples"] if int(s.get("k", -1)) == int(r["learner"])
                      and s.get("model_key") != "program"), None)
            z4 = bool(s and s.get("correct"))
        out.append({**r, "benchmark": "all", "z4": z4})
    return out


def zpd_contrast(rows, a, b, samples, V4R, delivered_only=False):
    use = [r for r in rows if not delivered_only or (r["delivered"][a] and r["delivered"][b])]
    delta = [{"benchmark": "all", "item_id": r["item_id"], "family_id": r["family_id"], "seed": int(r["seed"]),
              "delta": float(r["rescued"][a]) - float(r["rescued"][b])} for r in use]
    if len(delta) < 5:
        return None
    estimate, draws = V4R.bootstrap(delta, "delta", samples)
    lo, hi = np.quantile(draws, [.025, .975])
    p = float(min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))
    return {"estimate": float(np.mean([d["delta"] for d in delta])), "low": float(lo), "high": float(hi), "p": p,
            "n": len(delta), "samples": samples}


def zpd_summary(rows, samples, V4R):
    from mathmage.analysis.stats import holm
    out = {"units": len(rows), "rescue": {}, "delivered": {}, "help_needed": dict(Counter(str(r["help_needed"]) for r in rows))}
    for a in ARMS:
        out["rescue"][a] = float(np.mean([r["rescued"][a] for r in rows]))
        out["delivered"][a] = float(np.mean([r["delivered"][a] for r in rows]))
    z4 = [r["z4"] for r in rows if r["z4"] is not None]
    out["rescue"]["Z4 (recorded revision)"] = float(np.mean(z4)) if z4 else None
    out["rescue_any_Z0_Z3"] = float(np.mean([any(r["rescued"][a] for a in ARMS) for r in rows]))
    out["rescue_any_Z1_Z3_not_Z0"] = float(np.mean([any(r["rescued"][a] for a in ARMS[1:]) and not r["rescued"]["Z0"]
                                                    for r in rows]))
    out["primary"] = {f"{a} - {b}": zpd_contrast(rows, a, b, samples, V4R) for a, b in (("Z2", "Z0"), ("Z3", "Z0"),
                                                                                      ("Z2", "Z1"))}
    keys = [k for k, c in out["primary"].items() if c]
    for k, adj in zip(keys, holm([out["primary"][k]["p"] for k in keys]) if keys else []):
        out["primary"][k]["holm_p"] = adj
    out["secondary"] = {f"{a} - {b}": zpd_contrast(rows, a, b, samples, V4R) for a, b in (("Z1", "Z0"), ("Z3", "Z1"),
                                                                                        ("Z3", "Z2"))}
    out["delivered_only"] = {f"{a} - {b}": zpd_contrast(rows, a, b, samples, V4R, delivered_only=True)
                             for a, b in (("Z2", "Z0"), ("Z3", "Z0"), ("Z2", "Z1"), ("Z1", "Z0"))}
    out["cost_by_arm"] = {a: float(np.mean([r["cost_by_arm"][a] for r in rows])) for a in ARMS}
    by_level = defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r)
    out["by_level"] = {lvl: {a: float(np.mean([r["rescued"][a] for r in v])) for a in ARMS} | {"n": len(v)}
                       for lvl, v in sorted(by_level.items())}
    return out


# ----------------------------------------------------------------------------- zones (descriptive)
def zone_of(row):
    grades = row["candidate_grades"]
    right = [bool(grades.get(f"s0-{i}", {}).get("correct")) for i in range(3)]
    return "all right" if all(right) else "all wrong" if not any(right) else "mixed"


def by_zone(mm_rows, methods):
    zone = {(r["item_id"], int(r.get("seed", 0))): zone_of(r) for r in mm_rows}
    stage = {(r["item_id"], int(r.get("seed", 0))): sum(float(c["resource_cost_usd"] or 0) for c in r["_calls"]
                                                       if c["phase"] in ("stage0", "verify_forward"))
             for r in mm_rows}
    out = {"share": dict(Counter(zone.values()))}
    methods = {"Stage-0 posterior": [{"item_id": r["item_id"], "seed": int(r.get("seed", 0)),
                                      "final_correct": float(r["anytime"][0]["correct"]),
                                      "cost_usd": stage[(r["item_id"], int(r.get("seed", 0)))]} for r in mm_rows],
               **methods}
    for name, units in methods.items():
        cell = defaultdict(list)
        for u in units:
            k = (u["item_id"], int(u["seed"]))
            if k in zone:
                cell[zone[k]].append(u)
        extra_total = sum(u["cost_usd"] - stage[(u["item_id"], int(u["seed"]))] for v in cell.values() for u in v)
        out[name] = {z: {"accuracy": float(np.mean([u["final_correct"] for u in v])),
                         "cost": float(np.mean([u["cost_usd"] for u in v])),
                         "extra_cost": float(np.mean([u["cost_usd"] - stage[(u["item_id"], int(u["seed"]))] for u in v])),
                         "extra_share": (float(sum(u["cost_usd"] - stage[(u["item_id"], int(u["seed"]))] for u in v))
                                         / extra_total) if extra_total > 0 else None,
                         "revisions": float(np.mean([u.get("revisions", 0) for u in v])),
                         "n": len(v)} for z, v in sorted(cell.items())}
    return out


# ----------------------------------------------------------------------------- main analysis
def team_block(package, samples, procs, V6R, V8R, registry):
    from mathmage.analysis.stats import holm
    V4R = V6R.V4R
    mm_rows = V8R.wave5_rows(package)
    debate = V8R.wave5_job(package, "debate_p")
    units8 = json.loads((OUT_T / "v8_wave5_units" / f"{package}_bc.json").read_text(encoding="utf-8"))
    md = units8["MathMage-D"]
    fmts = {r["item_id"]: registry[r["item_id"]].answer_format for r in mm_rows}
    cisc_art = json.loads((V9 / "cisc_artifact.json").read_text(encoding="utf-8"))
    study_art = json.loads((RUNS / V8R.WAVE5_STUDY[package][2]).read_text(encoding="utf-8"))
    methods = {}
    for name, (job, key) in LIT.items():
        if name == "CISC":
            sc_rows = list(V8R.wave5_job(package, "sc_best").values()) if package == "sat26" else None
            methods[name] = cisc_units(package, registry, float(cisc_art["teams"][package]["T"]), sc_rows, mm_rows)
        elif name == "PoT self-consistency":
            methods[name] = pot_units(package, registry, mm_rows)
        elif key is not None:
            methods[name] = [unit_of(r, r["by_rounds"][key]["final_correct"], r["by_rounds"][key]["resource_cost_usd"])
                             for r in graded9(package, job)]
        else:
            methods[name] = [unit_of(r, r["final_correct"], r["resource_cost_usd"]) for r in graded9(package, job)]
    check = {}
    debate_check = []
    for r in graded9(package, "v9b_debate_p3"):
        key = (r["item_id"], int(r.get("seed", 0)))
        if key in debate:
            debate_check.append(abs(float(r["by_rounds"]["1"]["final_correct"]) - float(debate[key]["final_correct"])))
    check["debate_round1_vs_v8_max_abs_diff"] = float(max(debate_check)) if debate_check else None

    def safe(v):
        try:
            return V6R.summarize(v, samples)
        except ValueError:
            return None
    summaries = {n: safe(v) for n, v in {"MathMage-D": md, **methods}.items() if v}
    block = {"n_units": len(mm_rows), "methods": summaries, "checks": check, "L": {}, "secondary": {}}

    def contrast(a, b):
        try:
            return V4R.contrast(a, b, samples)
        except ValueError:
            return None
    for name, v in methods.items():
        block["L"][f"MathMage-D vs {name}"] = contrast(md, v)
    keys = [k for k, c in block["L"].items() if c]
    for k, adj in zip(keys, holm([block["L"][k]["p"] for k in keys]) if keys else []):
        block["L"][k]["holm_p"] = adj
    rc = graded9(package, "v9b_reconcile_p")
    block["secondary"]["ReConcile + program, the program voting"] = safe(
        [unit_of(r, r["final_correct_program_votes"], r["resource_cost_usd"]) for r in rc])
    block["secondary"]["MathMage-D vs ReConcile, the program voting"] = contrast(
        md, [unit_of(r, r["final_correct_program_votes"], r["resource_cost_usd"]) for r in rc])
    xo = graded9(package, "v9b_xolver_p")
    if xo:
        scores = [(s, c) for r in xo for s, c in zip(r["judge_scores"], r["entries_correct"])]
        block["secondary"]["Xolver judge"] = {
            "accuracy": float(np.mean([(s == 1) == c for s, c in scores])),
            "pass_rate": float(np.mean([s == 1 for s, _ in scores])),
            "precision": float(np.mean([c for s, c in scores if s == 1])) if any(s == 1 for s, _ in scores) else None}
    sr = graded9(package, "v9b_self_refine")
    if sr:
        block["secondary"]["Self-Refine"] = {"stops": dict(Counter(r["stop"] for r in sr)),
                                             "mean_iterations": float(np.mean([r["iterations"] for r in sr])),
                                             "no_rewrite": float(np.mean([r["iterations"] == 0 for r in sr])),
                                             "changed_answer": float(np.mean([r["history_correct"][-1] !=
                                                                              r["history_correct"][0] for r in sr])),
                                             "fixed": float(np.mean([(not r["history_correct"][0]) and
                                                                     r["history_correct"][-1] for r in sr])),
                                             "broke": float(np.mean([r["history_correct"][0] and
                                                                     not r["history_correct"][-1] for r in sr])),
                                             "stage0_accuracy": float(np.mean([r["stage0_correct"] for r in sr]))}
    dc = graded9(package, "v9b_dc_cu")
    if dc:
        block["secondary"]["Dynamic Cheatsheet"] = {"mean_words": float(np.mean([r["cheatsheet_words"] for r in dc])),
                                                    "max_words": int(max(r["cheatsheet_words"] for r in dc))}
    # matched cost: MathMage-D's price curve (one replay per price), read at each new baseline's mean cost
    t = json.loads((RUNS / "program_v8/mathmage_d_artifact.json").read_text(encoding="utf-8"))["teams"][package]
    grid = sorted({float(c["mu"]) for c in t.get("development_curve", [])} | {float(t["mu_D"])} |
                  ({50.0, 100.0, 1000.0} if package == "sat26" else {1000.0, 5000.0}))
    curve = []
    for mu in grid:
        u = md if abs(mu - float(t["mu_D"])) < 1e-12 else V8R.md_units(
            mm_rows, debate, study_art["posterior_params"], t["revision"], mu, t["cost_estimate_usd"], t["epsilon"],
            t["mode"], fmts, procs)
        curve.append({"mu": mu, "units": u, "cost": float(np.mean([x["cost_usd"] for x in u]))})
    matched = {}
    for name, v in methods.items():
        if not v:
            continue
        target = float(np.mean([x["cost_usd"] for x in v]))
        ok = [c for c in curve if c["cost"] <= target + 1e-12]
        if not ok:
            matched[name] = {"baseline_cost": target, "reachable": False}
            continue
        c = max(ok, key=lambda c: c["cost"])
        matched[name] = {"baseline_cost": target, "reachable": True, "mu": c["mu"], "cost": c["cost"],
                         "contrast": contrast(c["units"], v)}
    block["matched_cost"] = matched
    zrows = zpd_rows(package, debate)
    block["Z"] = zpd_summary(zrows, samples, V4R) if zrows else None
    block["zones"] = by_zone(mm_rows, {"MathMage-D": md, "Debate + program, 1 round":
                                       [V8R.unit_of(r, r["final_correct"], r["resource_cost_usd"]) for r in debate.values()],
                                       **methods})
    (OUT_T / "v9_units").mkdir(parents=True, exist_ok=True)
    (OUT_T / "v9_units" / f"{package}.json").write_text(json.dumps({"MathMage-D": md, **methods}), encoding="utf-8")
    return block


def fmt_c(c):
    if not c:
        return "n/a"
    star = "*" if c.get("holm_p", 1.0) < 0.05 else ""
    return (f"{100 * c['estimate']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}] p={c['p']:.3f}"
            + (f" holm={c['holm_p']:.3f}{star}" if "holm_p" in c else ""))


def write(out):
    lines = ["# v9 results (plan v9b)", ""]
    for package, b in out["teams"].items():
        lines += [f"## {package} ({b['n_units']} units)", "", "| Method | Acc. | 95% CI | Cost/problem |", "|---|---|---|---|"]
        for name, s in b["methods"].items():
            if s:
                lines.append(f"| {name} | {100 * s['macro']:.1f} | [{100 * s['low']:.1f}, {100 * s['high']:.1f}] | "
                             f"${s['cost']:.5f} |")
        for fam in ("L", "secondary"):
            lines += ["", f"### {fam}", ""]
            for k, c in b[fam].items():
                if isinstance(c, dict) and "estimate" in c:
                    lines.append(f"- {k}: {fmt_c(c)}")
                else:
                    lines.append(f"- {k}: {json.dumps(c)[:300]}")
        if b.get("Z"):
            z = b["Z"]
            lines += ["", "### Z (ZPD ladder)", "", f"- units {z['units']}; rescue {json.dumps(z['rescue'])}",
                      f"- delivered {json.dumps(z['delivered'])}; help needed {json.dumps(z['help_needed'])}"]
            for k, c in z["primary"].items():
                lines.append(f"- {k}: {fmt_c(c)}")
            for k, c in z["delivered_only"].items():
                lines.append(f"- delivered only {k}: {fmt_c(c)}")
        lines += ["", f"- checks: {json.dumps(b['checks'])}", ""]
    (OUT_T / "v9_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--procs", type=int, default=6)
    parser.add_argument("--teams", default="sat26,lane")
    parser.add_argument("--package", default=None)          # read by the guard (analysis/run_audited.py)
    args = parser.parse_args()
    V6R, V8R = _imports()
    registry = V8R.Registry8(V6R.Registry6())
    out = {"plan_v9b_sha256": json.loads((V9 / "plan_v9b.json").read_text(encoding="utf-8"))["sha256"]
           if (V9 / "plan_v9b.json").exists() else None, "teams": {}}
    for package in args.teams.split(","):
        out["teams"][package] = team_block(package, args.samples, args.procs, V6R, V8R, registry)
        print(f"[v9] {package} done", flush=True)
    OUT_T.mkdir(parents=True, exist_ok=True)
    (OUT_T / "v9_results.json").write_text(json.dumps(to_jsonable(out), indent=1), encoding="utf-8")
    write(out)
    print((OUT_T / "v9_results.md").read_text(encoding="utf-8")[:8000])


if __name__ == "__main__":
    main()
