"""Fit and freeze the v9 artifacts on the fourth wave (development data; no API calls).

1. MathMage-H (scripts/v9_mathmage_h.py): per team and effort, the deep re-solve's ability theta_deep (MAP, N(theta of
   the low-effort member, 2^2) prior) by the conditional likelihood of its answer given the stage-0 pool and the
   truth; its abstention rate ((no-answer + 1/2) / (n + 1)); its identity in the response model (its own, or the
   low-effort member's: the higher maximized conditional likelihood); its cost estimate (median recorded cost). Its
   price mu_H is chosen as mu_D was: the knee rule (the cheapest development operating point within one percentage
   point of the best development accuracy) on the development curve with the deep authors 2-fold family
   cross-fitted. Revision parameters and revision cost estimates are MathMage-D's frozen artifact, unchanged. Checks
   that MathMage-H without deep options reproduces MathMage-D on every development unit.
2. CISC (Taubenfeld et al., 2025): the softmax temperature per team, by the macro accuracy of the confidence-weighted
   vote of five samples on the fourth wave (grid of 80 log-spaced values in [1e-4, 1e4]; the median grid point of
   the highest-accuracy set). The open roster's five-sample votes average over 300 random subsets of the problem's
   24 pooled samples.

    python paper/run_audited.py scripts/v9_fit.py --package sat26 --team sat26 --out <part.json>
    python scripts/v9_fit.py merge --parts a.json b.json            # writes the two artifacts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import v8_mathmage_d as MD  # noqa: E402
import v9_mathmage_h as MH  # noqa: E402
from mathmage.experiments.artifacts import digest, file_digest  # noqa: E402
from mathmage.grading.equiv import cluster  # noqa: E402
from mathmage.team.posterior import Obs, PosteriorParams, TeamPosterior  # noqa: E402

RUNS = REPO / "runs/live_20261018"
V9 = Path(os.environ["V9_FIT_ROOT"]) if os.environ.get("V9_FIT_ROOT") else RUNS / "program_v9"   # env: tests only
D_ARTIFACT = RUNS / "program_v8/mathmage_d_artifact.json"
TEAMS = {"sat26": {"mm": RUNS / "program_v6/sat26/fresh_mm", "artifact": RUNS / "program_v6/offline_sat26/artifacts.json",
                   "debate_p": RUNS / "program_v7/sat26/fresh_debate_p", "member": "gpt-5-mini-low",
                   "deep": {"medium": "gpt-5-mini-medium", "high": "gpt-5-mini-high"}},
         "lane": {"mm": RUNS / "program_v6/lane/fresh_mm", "artifact": RUNS / "program_open/offline_open/artifacts.json",
                  "debate_p": RUNS / "program_v7/lane/fresh_debate_p", "member": "gpt-oss-120b-low",
                  "deep": {"medium": "gpt-oss-120b-medium", "high": "gpt-oss-120b-high"}}}
JOBS = {"medium": "v9a_deep_m", "high": "v9a_deep_h"}
PRIOR_SD = 2.0
T_GRID = np.logspace(-4, 4, 80)
SUBSETS, K = 300, 5


def registry():
    sys.path.insert(0, str(REPO / "paper"))
    import v6_results as V6R  # noqa: WPS433
    return V6R.Registry6()


def load_units(team, reg):
    """Fourth-wave units with a MathMage-16 record, its recorded debate + program revisions and both deep calls."""
    cfg = TEAMS[team]
    units = []
    for effort_job in JOBS.values():
        if not (V9 / team / effort_job / "graded").exists():
            raise SystemExit(f"{effort_job} has no graded rows for {team}")
    for fp in sorted((V9 / team / JOBS["high"] / "graded").glob("*.json")):
        mm_g = cfg["mm"] / "graded" / fp.name
        dp_g = cfg["debate_p"] / "graded" / fp.name
        if not (mm_g.exists() and dp_g.exists() and (V9 / team / JOBS["medium"] / "graded" / fp.name).exists()):
            continue
        rec = json.loads((cfg["mm"] / "agent" / fp.name).read_text(encoding="utf-8"))
        g = json.loads(mm_g.read_text(encoding="utf-8"))
        rec["_grades"], rec["_graded_anytime"] = g["candidate_grades"], g["anytime"]
        dp = json.loads(dp_g.read_text(encoding="utf-8"))
        revs = {int(s["k"]): (s["model_key"], s["answer"] or None, float(s["resource_cost_usd"]), bool(s["correct"]))
                for s in dp["samples"] if s["model_key"] != "program"}
        deeps = {}
        for effort, job in JOBS.items():
            row = json.loads((V9 / team / job / "graded" / fp.name).read_text(encoding="utf-8"))
            deeps[effort] = (cfg["deep"][effort], row["final_answer"] or None, float(row["resource_cost_usd"]),
                             bool(row["final_correct"]))
        units.append({"name": fp.name, "rec": rec, "revs": revs, "deeps": deeps, "fmt": reg[rec["item_id"]].answer_format,
                      "benchmark": g["benchmark"], "family": g.get("family_id", rec["item_id"]),
                      "item_id": rec["item_id"], "seed": int(g.get("seed", 0))})
    return units


def deep_nll(theta, terms, params, key, identity, abstain, theta0):
    p = MH.with_deep(params, {key: {"theta": float(theta), "abstain": abstain, "identity": identity}})
    post = TeamPosterior(p)
    total = (float(theta) - theta0) ** 2 / (2 * PRIOR_SD ** 2)
    for s, lab, truth in terms:
        if lab < 0:
            continue                                   # an abstention carries no information about theta
        obs0 = s["obs"]
        C = s["C"]
        C0 = max([o.cluster for o in obs0 if o.cluster >= 0], default=-1) + 1
        full = np.stack([lw + post._sequence(obs0 + [Obs(key, lab, 0.0)], C, k, ks) for lw, k, ks in post.components()])
        base = np.stack([lw + post._sequence(obs0, C0, k, ks) for lw, k, ks in post.components()])
        h = C if truth is None else truth
        h0 = h if h < C0 else C0
        total -= logsumexp(full[:, h, :]) - logsumexp(base[:, h0, :])
    return float(total)


def fit_deep(team, units, params):
    cfg = TEAMS[team]
    theta0 = params.agent(cfg["member"]).theta
    out = {}
    for effort, key in cfg["deep"].items():
        terms = [MH.deep_terms(u["rec"], params, u["fmt"], key, u["deeps"][effort][1], u["deeps"][effort][3])
                 for u in units]
        n_none = sum(lab < 0 for _, lab, _ in terms)
        abstain = (n_none + 0.5) / (len(terms) + 1)
        fits = {}
        for identity in (key, cfg["member"]):
            res = minimize_scalar(deep_nll, bounds=(-8.0, 10.0), method="bounded",
                                  args=(terms, params, key, identity, abstain, theta0), options={"xatol": 1e-3})
            fits["own" if identity == key else "shared"] = {"theta": float(res.x), "nll": float(res.fun),
                                                            "identity": identity}
        choice = min(fits, key=lambda name: fits[name]["nll"])
        costs = [u["deeps"][effort][2] for u in units if u["deeps"][effort][2] > 0]
        out[effort] = {"key": key, "theta": fits[choice]["theta"], "abstain": abstain, "a": 1.0,
                       "identity": fits[choice]["identity"], "identity_choice": choice, "fits": fits,
                       "cost_estimate_usd": float(median(costs)) if costs else 0.0, "n_units": len(terms),
                       "n_no_answer": n_none,
                       "accuracy": float(np.mean([u["deeps"][effort][3] for u in units])) if units else None,
                       "theta_member": theta0}
    return out


def macro(rows, field="correct"):
    by = defaultdict(list)
    for r in rows:
        by[r["benchmark"]].append(r[field])
    return float(np.mean([np.mean(v) for v in by.values()]))


GRIDS = {"sat26": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 23.15],     # MathMage-D's grids
         "lane": [0.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 420.31]}
KNEE_POINTS = 0.01      # the knee rule of MathMage-16 and MathMage-D


def _deep_params(params, deep):
    return MH.with_deep(params, {d["key"]: {"theta": d["theta"], "abstain": d["abstain"], "identity": d["identity"]}
                                 for d in deep.values()})


def _fold(family):
    return zlib.crc32(family.encode()) % 2


def _dev_chunk(args):
    """Score a chunk of development units at every price (in a subprocess; registry() installs the grading guard and
    the audited equivalence here, as in the main process)."""
    team, names, folds, grid = args
    reg = registry()
    params = PosteriorParams.from_dict(json.loads(TEAMS[team]["artifact"].read_text(encoding="utf-8"))["posterior_params"])
    d_art = json.loads(D_ARTIFACT.read_text(encoding="utf-8"))["teams"][team]
    rev = MD.RevisionParams(**d_art["revision"])
    mu_d, est = float(d_art["mu_D"]), dict(d_art["cost_estimate_usd"])
    eps, mode = d_art["epsilon"], d_art["mode"]
    out, mismatches = [], 0
    for u in [u for u in load_units(team, reg) if u["name"] in names]:
        d = MD.mathmage_d(u["rec"], params, rev, mu_d, u["fmt"], u["revs"], est, epsilon=eps, mode=mode)
        h0 = MH.mathmage_h(u["rec"], MH.with_deep(params, {}), rev, mu_d, u["fmt"], u["revs"], {}, est,
                           epsilon=eps, mode=mode)
        if (d["correct"], round(d["cost"], 12), d["bought"]) != (h0["correct"], round(h0["cost"], 12),
                                                                [x for _, x in h0["bought"]]):
            mismatches += 1
        fd = folds[str(_fold(u["family"]))]
        hp = _deep_params(params, fd)
        est_h = {**est, **{x["key"]: x["cost_estimate_usd"] for x in fd.values()}}
        for mu in grid:
            h = MH.mathmage_h(u["rec"], hp, rev, mu, u["fmt"], u["revs"], u["deeps"], est_h, epsilon=eps, mode=mode)
            dd = MD.mathmage_d(u["rec"], params, rev, mu, u["fmt"], u["revs"], est, epsilon=eps, mode=mode)
            out.append({"name": u["name"], "benchmark": u["benchmark"], "mu": mu, "h": h["correct"],
                        "h_cost": h["cost"], "d": dd["correct"], "d_cost": dd["cost"],
                        "deep": [x for kind, x in h["bought"] if kind == "deep"]})
    return out, mismatches


def check_and_dev(team, units, params, procs=6):
    """(1) MathMage-H without deep options == MathMage-D on every unit. (2) MathMage-H's price mu_H by the knee rule on
    the development curve, with the deep authors 2-fold family cross-fitted (as mu_D was chosen), so no unit is scored
    with a deep ability fitted on it. (3) The final deep authors are fitted on every development unit."""
    from concurrent.futures import ProcessPoolExecutor
    deep = fit_deep(team, units, params)
    folds = {str(k): fit_deep(team, [u for u in units if _fold(u["family"]) != k], params) for k in (0, 1)}
    names = [u["name"] for u in units]
    chunks = [set(names[i::procs]) for i in range(procs)]
    with ProcessPoolExecutor(max_workers=procs) as pool:
        parts = list(pool.map(_dev_chunk, [(team, c, folds, GRIDS[team]) for c in chunks]))
    rows_all = [r for rows, _ in parts for r in rows]
    mismatches = sum(m for _, m in parts)
    curve = []
    for mu in GRIDS[team]:
        rows = [r for r in rows_all if r["mu"] == mu]
        curve.append({"mu": mu, "accuracy": macro(rows, "h"), "cost_usd": float(np.mean([r["h_cost"] for r in rows])),
                      "mathmage_d_accuracy": macro(rows, "d"),
                      "mathmage_d_cost_usd": float(np.mean([r["d_cost"] for r in rows])),
                      "deep_rate": {e: float(np.mean([e in r["deep"] for r in rows])) for e in ("medium", "high")},
                      "n": len(rows)})
    best = max(c["accuracy"] for c in curve)
    knee = min([c for c in curve if c["accuracy"] >= best - KNEE_POINTS], key=lambda c: (c["cost_usd"], -c["mu"]))
    dev = {"units": len(units), "mathmage_d_vs_h_without_deep_mismatches": mismatches,
           "mu_H": knee["mu"], "knee_point": knee, "development_curve": curve,
           "deep_by_fold": {k: {e: {kk: v[kk] for kk in ("theta", "abstain", "identity", "cost_estimate_usd")}
                                for e, v in f.items()} for k, f in folds.items()},
           "deep_medium": {"accuracy": macro([{"benchmark": u["benchmark"], "correct": float(u["deeps"]["medium"][3])}
                                              for u in units]),
                           "cost": float(np.mean([u["deeps"]["medium"][2] for u in units]))},
           "deep_high": {"accuracy": macro([{"benchmark": u["benchmark"], "correct": float(u["deeps"]["high"][3])}
                                            for u in units]),
                         "cost": float(np.mean([u["deeps"]["high"][2] for u in units]))},
           "rule": "knee rule (cheapest development operating point within one percentage point of the best), deep "
                   "authors 2-fold family cross-fitted; MathMage-16 runs to mu_H, then the menu runs at mu_H"}
    return deep, dev


# ----------------------------------------------------------------------------- CISC
def cisc_vote(answers, correct, conf, fmt, T, labels=None):
    index = [i for i in range(len(answers)) if answers[i]]
    if not index:
        return 0.0
    labs = labels if labels is not None else dict(zip(index, cluster([answers[i] for i in index], fmt)))
    c = np.array([conf[i] if conf[i] is not None else 0.0 for i in index], dtype=float) / T
    w = np.exp(c - c.max())
    score = defaultdict(float)
    for i, wi in zip(index, w):
        score[labs[i]] += wi
    best = max(score.values())
    tops = [lab for lab, v in score.items() if v >= best * (1 - 1e-12)]
    right = {labs[i] for i in index if correct[i]}
    return sum(lab in right for lab in tops) / len(tops)


def cisc_units(team, reg):
    """Per problem: the five (2026 team) or 24 pooled (open roster) samples with answers, grades, confidences."""
    by = defaultdict(list)
    for fp in sorted((V9 / team / "v9a_cisc" / "graded").glob("*.json")):
        row = json.loads(fp.read_text(encoding="utf-8"))
        by[row["item_id"]].append(row)
    out = []
    for item_id, rows in sorted(by.items()):
        samples = [s for r in sorted(rows, key=lambda r: r["seed"]) for s in r["samples"]]
        out.append({"item_id": item_id, "benchmark": rows[0]["benchmark"], "fmt": reg[item_id].answer_format,
                    "answers": [s["answer"] for s in samples], "correct": [bool(s["correct"]) for s in samples],
                    "conf": [s["confidence"] for s in samples]})
    return out


def fit_cisc(team, reg):
    units = cisc_units(team, reg)
    curve = []
    subsets = {}
    for u in units:
        n = len(u["answers"])
        index = [i for i in range(n) if u["answers"][i]]
        u["labels"] = dict(zip(index, cluster([u["answers"][i] for i in index], u["fmt"]))) if index else {}
        if n > K:
            rng = np.random.default_rng(int(digest(["cisc", u["item_id"]])[:8], 16))
            subsets[u["item_id"]] = [rng.choice(n, K, replace=False) for _ in range(SUBSETS)]
    for T in T_GRID:
        rows = []
        for u in units:
            if u["item_id"] in subsets:
                value = float(np.mean([cisc_vote([u["answers"][i] for i in s], [u["correct"][i] for i in s],
                                                 [u["conf"][i] for i in s], u["fmt"], T,
                                                 {j: u["labels"][i] for j, i in enumerate(s) if i in u["labels"]})
                                       for s in subsets[u["item_id"]]]))
            else:
                value = cisc_vote(u["answers"], u["correct"], u["conf"], u["fmt"], T, u["labels"])
            rows.append({"benchmark": u["benchmark"], "correct": value})
        curve.append({"T": float(T), "accuracy": macro(rows)})
    best = max(c["accuracy"] for c in curve)
    plateau = [j for j, c in enumerate(curve) if c["accuracy"] >= best - 1e-12]
    chosen = curve[plateau[len(plateau) // 2]]
    parsed = [c is not None for u in units for a, c in zip(u["answers"], u["conf"]) if a]
    return {"T": chosen["T"], "accuracy_at_T": chosen["accuracy"], "best_accuracy": best,
            "sc_accuracy_T_inf": curve[-1]["accuracy"], "curve": curve, "problems": len(units),
            "confidence_parse_rate": float(np.mean(parsed)) if parsed else None,
            "rule": "median grid point of the highest-accuracy set; T grid = 80 log-spaced values in [1e-4, 1e4]"}


def fit_cisc_team(team):
    """CISC's temperature only (the user's decision of 2026-11-19 left the think-harder action out of plan v9b)."""
    reg = registry()
    n = len(list((V9 / team / "v9a_cisc" / "graded").glob("*.json")))
    return {"team": team, "cisc": fit_cisc(team, reg), "data": {"cisc_units": n}}


def fit_team(team, procs=6):
    reg = registry()
    params = PosteriorParams.from_dict(json.loads(TEAMS[team]["artifact"].read_text(encoding="utf-8"))["posterior_params"])
    units = load_units(team, reg)
    deep, dev = check_and_dev(team, units, params, procs)
    return {"team": team, "deep": deep, "development": dev, "cisc": fit_cisc(team, reg),
            "data": {"units": len(units), "units_sha256": digest(sorted(u["name"] for u in units))}}


def merge(parts, out_h, out_c):
    teams = [json.loads(Path(p).read_text(encoding="utf-8")) for p in parts]
    if not any("deep" in t for t in teams):                # CISC only
        stamp = datetime.now(timezone.utc).isoformat()
        c = {"created_at_utc": stamp, "method": "CISC",
             "code_sha256": {"v9_fit.py": file_digest(Path(__file__))}, "teams": {t["team"]: t["cisc"] for t in teams}}
        c["sha256"] = digest(c)
        Path(out_c).write_text(json.dumps(c, indent=1), encoding="utf-8")
        print(json.dumps({"file": str(out_c), "sha256": c["sha256"]}))
        return
    d_art = json.loads(D_ARTIFACT.read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).isoformat()
    code = {"v9_mathmage_h.py": file_digest(REPO / "scripts/v9_mathmage_h.py"),
            "v9_fit.py": file_digest(Path(__file__)), "v8_mathmage_d.py": file_digest(REPO / "scripts/v8_mathmage_d.py")}
    h = {"created_at_utc": stamp, "method": "MathMage-H", "code_sha256": code,
         "mathmage_d_artifact_sha256": file_digest(D_ARTIFACT),
         "rule": "MathMage-D's frozen revision artifact plus one deep re-solve per effort in the revision-phase menu; "
                 "price mu_H by the knee rule on the cross-fitted development curve; deep authors fitted on the fourth "
                 "wave (scripts/v9_fit.py)", "teams": {}}
    c = {"created_at_utc": stamp, "method": "CISC", "code_sha256": code, "teams": {}}
    for t in teams:
        team = t["team"]
        base = d_art["teams"][team]
        h["teams"][team] = {"deep": t["deep"], "mu_H": t["development"]["mu_H"], "mu_D": base["mu_D"],
                            "revision": base["revision"],
                            "cost_estimate_usd": base["cost_estimate_usd"], "epsilon": base["epsilon"],
                            "mode": base["mode"], "max_revisions": base["max_revisions"],
                            "development": t["development"], "data": t["data"]}
        c["teams"][team] = t["cisc"]
    for art, path in ((h, out_h), (c, out_c)):
        art["sha256"] = digest(art)
        Path(path).write_text(json.dumps(art, indent=1), encoding="utf-8")
        print(json.dumps({"file": str(path), "sha256": art["sha256"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="fit", choices=["fit", "merge"])
    parser.add_argument("--team", choices=list(TEAMS))
    parser.add_argument("--package")
    parser.add_argument("--out")
    parser.add_argument("--parts", nargs="*")
    parser.add_argument("--procs", type=int, default=6)
    parser.add_argument("--cisc-only", action="store_true")
    args = parser.parse_args()
    if args.command == "merge":
        merge(args.parts, V9 / "mathmage_h_artifact.json", V9 / "cisc_artifact.json")
        return
    if args.cisc_only:
        result = fit_cisc_team(args.team)
        Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
        c = result["cisc"]
        print(json.dumps({"team": args.team, "T": c["T"], "accuracy_at_T": c["accuracy_at_T"],
                          "sc_accuracy_T_inf": c["sc_accuracy_T_inf"], "parse": c["confidence_parse_rate"],
                          "problems": c["problems"]}, indent=1))
        return
    result = fit_team(args.team, args.procs)
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    d = result["deep"]
    print(json.dumps({"team": args.team, "deep": {e: {k: v[k] for k in ("theta", "abstain", "identity_choice",
                                                                         "cost_estimate_usd", "accuracy")}
                                                   for e, v in d.items()},
                      "mu_H": result["development"]["mu_H"], "knee": result["development"]["knee_point"],
                      "curve": [(c["mu"], round(100 * c["accuracy"], 2), round(100 * c["cost_usd"], 3),
                                 round(100 * c["mathmage_d_accuracy"], 2), round(100 * c["mathmage_d_cost_usd"], 3),
                                 c["deep_rate"]) for c in result["development"]["development_curve"]],
                      "deep_medium": result["development"]["deep_medium"],
                      "deep_high": result["development"]["deep_high"], "cisc_T": result["cisc"]["T"],
                      "cisc_acc": result["cisc"]["accuracy_at_T"], "sc_acc": result["cisc"]["sc_accuracy_T_inf"]},
                     indent=1))


if __name__ == "__main__":
    main()
