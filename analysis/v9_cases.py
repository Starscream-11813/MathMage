"""Material for the qualitative appendix's fifth-wave cases (read-only; no API calls, no grading calls).

    python analysis/run_audited.py analysis/v9_cases.py --package sat26

For each case problem it records the stage-0 pool, the logged actions MathMage-16 bought up to mu_D (with their
value per dollar), the judge's verdicts, MathMage-D's replayed revision phase (scripts/v8_mathmage_d.mathmage_d with
the frozen artifact: which revisions it bought, its answer, confidence and cost) and every baseline's answer, outcome
and cost. It also counts, per team, the stage-0 patterns the cases stand for, rescues and losses against every
baseline (runs MathMage-D answers correctly and the baseline does not, and the reverse; expected counts where a vote
is tied), what the bought revisions changed, and the help ladder's least sufficient rung. Per-unit outcomes are the
audited ones written by analysis/v8_results.py and analysis/v9_results.py (results/tables/{v8_wave5_units,v9_units}).

Writes results/tables/v9_cases.json (read by analysis/v9_macros.py for the rescue table) and v9_cases.md.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402
import v6_results as V6R  # noqa: E402  (the grading guard)
import v8_results as V8R  # noqa: E402
import v9_results as V9R  # noqa: E402
import v8_mathmage_d as MD  # noqa: E402
from mathmage.analysis.frontier import stop_index  # noqa: E402
from mathmage.grading.equiv import cluster  # noqa: E402
from mathmage.team.posterior import PosteriorParams  # noqa: E402

V4R = V6R.V4R
RUNS = REPO / "runs/live_20261018"
OUT_T = REPO / "results/tables"
# the fourteen prespecified baselines, in the order of Table 2
BASELINES = {"vote": "Majority vote", "SC@5": "Strongest SC@5", "CISC": "CISC",
             "PoT self-consistency": "PoT self-consistency", "USC + program": "USC + program",
             "MoA + program": "MoA + program", "Self-MoA": "Self-MoA", "ReConcile + program": "ReConcile + program",
             "debate + program": "Debate + program", "Debate + program, 2 rounds": "Debate + program, two rounds",
             "Debate + program, 3 rounds": "Debate + program, three rounds", "Self-Refine": "Self-Refine",
             "Dynamic Cheatsheet": "Dynamic Cheatsheet", "Xolver + program": "Xolver + program"}
CASES = [("sat26", "hmmt_nov_2026_guts/27", None), ("sat26", "cmm_2026/tb_04", None),
         ("lane", "hmmt_nov_2026/team_04", None), ("sat26", "cmm_2026/ind_08", None),
         ("sat26", "nysml_2026/team_03", None), ("sat26", "hmmt_nov_2026/team_07", None)]
LADDER_CASE = ("sat26", "hmmt_nov_2026/team_07")


def gold_table():
    g = {}
    for reg in ("registry_v8", "registry_v8c"):
        p = REPO / "data" / reg / "answers.parquet"
        if p.exists():
            for _, r in pd.read_parquet(p).iterrows():
                g.setdefault(r["item_id"], r["answer"])
    return g


def key_of(r):
    return r["item_id"], int(r.get("seed", 0))


def same_answer(a, b, fmt):
    return a is not None and b is not None and len(set(cluster([a, b], fmt))) == 1


def unit_tables(package, rows, registry):
    """(item, seed) -> {method: unit} for MathMage-D and the fourteen baselines (audited per-unit outcomes)."""
    _, _, art_rel = V8R.WAVE5_STUDY[package]
    artifact = json.loads((RUNS / art_rel).read_text(encoding="utf-8"))
    study = V6R.SAT26 if package == "sat26" else V6R.OPEN
    methods = V4R.mathmage_methods(rows, study, artifact, registry)
    tabs = {"vote": {key_of(u): u for u in methods["vote"]}}
    for name, v in {**json.loads((OUT_T / "v8_wave5_units" / f"{package}_bc.json").read_text(encoding="utf-8")),
                    **json.loads((OUT_T / "v9_units" / f"{package}.json").read_text(encoding="utf-8"))}.items():
        tabs[name] = {key_of(u): u for u in v}
    if package == "sat26":
        tabs["SC@5"] = {k: V8R.unit_of(r, r["final_correct"], r["resource_cost_usd"])
                        for k, r in V8R.wave5_job(package, "sc_best").items()}
    else:
        tabs["SC@5"] = {key_of(u): u for u in V4R.pooled_sc(rows, registry, [5])[5]}
    return tabs


def stage0(row):
    cands = {c["id"]: c for c in row["_candidates"]}
    out = []
    for cid in ("s0-0", "s0-1", "s0-2", "s0-tool"):
        c = cands.get(cid) or {}
        ok = c.get("valid", True) and c.get("answer") is not None
        out.append({"id": cid, "model": c.get("model_key"), "answer": c.get("answer") if ok else None,
                    "correct": bool(row["candidate_grades"].get(cid, {}).get("correct")),
                    "check": (c.get("evidence") or {}).get("status")})
    return out


def counts(package, rows, tabs, registry):
    md = tabs["MathMage-D"]
    keys = [key_of(r) for r in rows]
    out = {"n": len(keys), "rescues": {}}
    md_cost = sum(md[k]["cost_usd"] for k in keys) / len(keys)
    for name, label in BASELINES.items():
        b = tabs[name]
        common = [k for k in keys if k in b]
        rescued = sum(md[k]["final_correct"] * (1 - b[k]["final_correct"]) for k in common)
        lost = sum((1 - md[k]["final_correct"]) * b[k]["final_correct"] for k in common)
        cost = sum(b[k]["cost_usd"] for k in common) / len(common)
        out["rescues"][name] = {"label": label, "n": len(common), "rescued": rescued, "lost": lost,
                                "cost_ratio": cost / md_cost}
    alone_right = [k for k in keys if md[k]["final_correct"] == 1 and all(tabs[b][k]["final_correct"] == 0
                                                                          for b in BASELINES)]
    alone_wrong = [k for k in keys if md[k]["final_correct"] == 0 and all(tabs[b][k]["final_correct"] == 1
                                                                          for b in BASELINES)]
    out["alone_right"], out["alone_wrong"] = [list(k) for k in alone_right], [list(k) for k in alone_wrong]
    by = {key_of(r): r for r in rows}
    pats = {}
    for r in rows:
        k = key_of(r)
        fmt = registry[r["item_id"]].answer_format
        s0 = stage0(r)
        mem, prog = s0[:3], s0[3]
        n_right = sum(m["correct"] for m in mem)
        wrong = [m["answer"] for m in mem if not m["correct"]]
        tags = []
        if n_right == 3:
            tags.append("every member right")
        if n_right == 1 and len(wrong) == 2 and same_answer(wrong[0], wrong[1], fmt):
            tags.append("two members agree on a wrong answer, the third right")
        if n_right == 0 and not prog["correct"]:
            tags.append("no member and no first program right")
        if n_right == 0 and prog["correct"]:
            tags.append("only the program right")
        if (n_right == 0 and all(m["answer"] is not None for m in mem)
                and same_answer(mem[0]["answer"], mem[1]["answer"], fmt)
                and same_answer(mem[0]["answer"], mem[2]["answer"], fmt)):
            tags.append("the members agree on one wrong answer")
        for t in tags:
            pats.setdefault(t, []).append(k)
    out["patterns"] = {}
    for t, ks in pats.items():
        cell = {"n": len(ks), "methods": {}}
        for name in ["MathMage-D", *BASELINES]:
            cell["methods"][name] = {"correct": sum(tabs[name][k]["final_correct"] for k in ks),
                                     "cost_per_1k": 1000 * sum(tabs[name][k]["cost_usd"] for k in ks) / len(ks)}
        if t == "every member right":
            art = json.loads((RUNS / "program_v8/mathmage_d_artifact.json").read_text(encoding="utf-8"))
            mu = float(art["teams"][package]["mu_D"])
            cell["bought_nothing"] = sum(1 for k in ks if stop_index(by[k]["anytime"], mu) == 0
                                         and not md[k].get("revisions"))
        out["patterns"][t] = cell
    art = json.loads((RUNS / "program_v8/mathmage_d_artifact.json").read_text(encoding="utf-8"))
    mu = float(art["teams"][package]["mu_D"])
    base = {k: bool(by[k]["anytime"][stop_index(by[k]["anytime"], mu)]["correct"]) for k in keys}
    out["revision"] = {"units_with_revision": sum(1 for k in keys if md[k].get("revisions")),
                       "fixed": sum(1 for k in keys if not base[k] and md[k]["final_correct"] == 1),
                       "broke": sum(1 for k in keys if base[k] and md[k]["final_correct"] == 0)}
    z = V9R.graded9(package, "v9b_zpd")
    out["ladder"] = {"learners": len(z), "least_rung": dict(Counter(str(r["help_needed"]) for r in z))}
    return out


def cisc_pick(samples, T):
    score = {}
    for s in samples:
        if s.get("answer"):
            score[s["answer"]] = score.get(s["answer"], 0.0) + math.exp((s.get("confidence") or 0.0) / T)
    return max(score, key=score.get) if score else None


def case_detail(package, row, tabs, registry, gold, art, jobs, cisc_T):
    k = key_of(row)
    rec = row["_record"]
    fmt = registry[k[0]].answer_format
    t = art["teams"][package]
    study_art = json.loads((RUNS / V8R.WAVE5_STUDY[package][2]).read_text(encoding="utf-8"))
    params = PosteriorParams.from_dict(study_art["posterior_params"])
    rp = MD.RevisionParams(**t["revision"])
    mu = float(t["mu_D"])
    steps, logged = row["anytime"], rec["meta"]["anytime"]
    kd = stop_index(steps, mu)
    cands = {c["id"]: c for c in rec["candidates"]}
    revs = V8R._revisions(jobs["debate"][k])
    r = MD.mathmage_d(rec, params, rp, mu, fmt, revs, t["cost_estimate_usd"], epsilon=t["epsilon"], mode=t["mode"])
    extra = [(revs[i][0], revs[i][1]) for i in r["bought"]]
    s = MD.state_at(rec, params, r["k"], fmt, extra)
    post = MD.EchoPosterior(params, rp)
    obs = s["obs"] + [MD.RevObs(a, lab, s["shown"]) for (a, _), lab in zip(extra, s["rev_labels"])]
    res = post.compute(obs, s["evidence"], s["C"], selectable=s["selectable"])
    answer = next((c["answer"] for c, lab in zip(s["pool"], s["labels"]) if lab == res.best), None)
    if answer is None:
        answer = next((a for (_, a), lab in zip(extra, s["rev_labels"]) if lab == res.best), None)
    unit = {"team": package, "item_id": k[0], "seed": k[1], "gold": gold.get(k[0]), "problem": registry[k[0]].problem,
            "mu_D": mu, "stage0": stage0(row),
            "vote": cands.get(row.get("initial_vote_id"), {}).get("answer"),
            "steps": [{"answer": logged[i].get("best_answer"), "confidence": steps[i].get("confidence"),
                       "correct": steps[i].get("correct"), "cost_usd": steps[i].get("cost_usd"),
                       "bought": ({x: (steps[i].get("chosen") or {}).get(x) for x in ("kind", "voc", "ratio", "cost")}
                                  if i < kd else None)} for i in range(kd + 1)],
            "judges": [{"judge": e.get("judge"), "options": [cands.get(o, {}).get("answer") for o in e.get("options", [])],
                        "verdict": e.get("verdict")} for e in rec.get("trace", []) if e.get("event") == "judge"],
            "later": [{"phase": c.get("phase"), "answer": c.get("answer")} for c in rec["candidates"]
                      if not c["id"].startswith("s0-")],
            "mathmage_d": {"answer": answer, "correct": r["correct"], "confidence": r["confidence"], "cost_usd": r["cost"],
                           "revisions_bought": [{"model": revs[i][0], "answer": revs[i][1], "cost_usd": revs[i][2],
                                                 "correct": revs[i][3]} for i in r["bought"]]},
            "baselines": {}}
    for name in BASELINES:
        u = tabs[name].get(k)
        unit["baselines"][name] = {"correct": u["final_correct"], "cost_usd": u["cost_usd"]} if u else None
    shown = unit["baselines"]
    shown["vote"]["answer"] = unit["vote"]
    d = jobs["debate"].get(k)
    if d:
        shown["debate + program"]["answers"] = [x.get("answer") for x in d["samples"]]
    for name, job, field in (("USC + program", "usc", "usc_answer"), ("MoA + program", "moa", "moa_answer")):
        x = jobs[job].get(k)
        if x:
            shown[name]["answer"] = x.get(field)
    x = jobs.get("sc", {}).get(k)
    if x:
        shown["SC@5"]["answers"] = [y.get("answer") for y in x["samples"]]
    x = jobs["v9b_debate_p3"].get(k)
    if x:
        for rr, name in (("2", "Debate + program, 2 rounds"), ("3", "Debate + program, 3 rounds")):
            shown[name]["answers"] = x["by_rounds"][rr]["answers"]
    x = jobs["v9b_reconcile_p"].get(k)
    if x:
        shown["ReConcile + program"].update({"answers": x["final_answers"], "rounds": x["rounds_run"]})
    for job, name in (("v9b_xolver_p", "Xolver + program"), ("v9b_self_refine", "Self-Refine"),
                      ("v9b_dc_cu", "Dynamic Cheatsheet"), ("v9b_self_moa", "Self-MoA")):
        x = jobs[job].get(k)
        if x:
            shown[name]["answer"] = x.get("final_answer")
    x = jobs["v9b_cisc"].get(k)
    if x and package == "sat26":
        shown["CISC"]["answer"] = cisc_pick(x["samples"], cisc_T)
    x = jobs["v9b_pot"].get(k)
    if x:
        shown["PoT self-consistency"]["answers"] = x.get("answers")
    return unit


def ladder(package, item_id):
    out = []
    for p in sorted((RUNS / "program_v9" / package / "v9b_zpd" / "agent").glob("*.json")):
        a = json.loads(p.read_text(encoding="utf-8"))
        if a["item_id"] != item_id:
            continue
        out.append({"learner": a["members"][a["learner"]], "tutor": a["members"][a["tutor"]], "level": a["level"],
                    "answers": {z: (a["outcomes"].get(z) or {}).get("answer") for z in ("Z0", "Z1", "Z2", "Z3")},
                    "help": {z: {"words": a["helps"][z]["words"], "delivered": a["helps"][z]["delivered"],
                                 "text": a["helps"][z]["text"]} for z in ("Z1", "Z2", "Z3")}})
    return out


def main():
    registry = V8R.Registry8(V6R.Registry6())
    gold = gold_table()
    art = json.loads((RUNS / "program_v8/mathmage_d_artifact.json").read_text(encoding="utf-8"))
    cisc_art = json.loads((RUNS / "program_v9/cisc_artifact.json").read_text(encoding="utf-8"))
    out = {"teams": {}, "cases": [], "ladder": {}}
    for package in ("sat26", "lane"):
        rows = V8R.wave5_rows(package)
        tabs = unit_tables(package, rows, registry)
        out["teams"][package] = counts(package, rows, tabs, registry)
        jobs = {"debate": V8R.wave5_job(package, "debate_p"), "usc": V8R.wave5_job(package, "usc_p"),
                "moa": V8R.wave5_job(package, "moa_p")}
        if package == "sat26":
            jobs["sc"] = V8R.wave5_job(package, "sc_best")
        for job in ("v9b_reconcile_p", "v9b_debate_p3", "v9b_xolver_p", "v9b_self_refine", "v9b_dc_cu",
                    "v9b_self_moa", "v9b_cisc", "v9b_pot"):
            jobs[job] = {key_of(r): r for r in V9R.graded9(package, job)}
        wanted = {item for team, item, _ in CASES if team == package}
        for row in sorted(rows, key=key_of):
            if row["item_id"] in wanted:
                out["cases"].append(case_detail(package, row, tabs, registry, gold, art, jobs,
                                                float(cisc_art["teams"][package]["T"])))
        print(f"[cases] {package} done", flush=True)
    out["ladder"] = {LADDER_CASE[1]: ladder(*LADDER_CASE)}
    OUT_T.mkdir(parents=True, exist_ok=True)
    (OUT_T / "v9_cases.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    lines = ["# Qualitative cases (fifth wave)", ""]
    for package, c in out["teams"].items():
        lines += [f"## {package}: {c['n']} runs", "", "| Baseline | Rescued | Lost | Cost / MathMage |", "|---|---|---|---|"]
        for name, x in c["rescues"].items():
            lines.append(f"| {x['label']} | {x['rescued']:.1f} | {x['lost']:.1f} | {x['cost_ratio']:.2f} |")
        lines += ["", f"- MathMage alone right: {c['alone_right']}; alone wrong: {c['alone_wrong']}",
                  f"- revisions: {json.dumps(c['revision'])}", f"- ladder: {json.dumps(c['ladder'])}"]
        for t, cell in c["patterns"].items():
            lines.append(f"- {t}: n={cell['n']} " + "; ".join(f"{m}={v['correct']:.1f} (${v['cost_per_1k']:.2f}/1k)"
                                                             for m, v in cell["methods"].items())
                         + (f"; bought nothing on {cell['bought_nothing']}" if "bought_nothing" in cell else ""))
        lines.append("")
    for u in out["cases"]:
        m = u["mathmage_d"]
        lines += [f"## {u['team']} {u['item_id']} seed {u['seed']} (gold {u['gold']})",
                  f"- stage 0: {[(s['model'], s['answer'], s['correct']) for s in u['stage0']]}",
                  f"- steps: {[(s['answer'], round(s['confidence'], 3), s['bought']) for s in u['steps']]}",
                  f"- judges: {u['judges']}",
                  f"- MathMage-D: {m['answer']} ({m['correct']}), confidence {m['confidence']:.3f}, ${m['cost_usd']:.4f}, "
                  f"revisions {m['revisions_bought']}",
                  "- baselines: " + "; ".join(f"{n}: {json.dumps(b, ensure_ascii=False)}" for n, b in u["baselines"].items()),
                  ""]
    (OUT_T / "v9_cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT_T / "v9_cases.md").read_text(encoding="utf-8")[:6000])


if __name__ == "__main__":
    main()
