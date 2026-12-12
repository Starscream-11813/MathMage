"""Offline count of the value-floor edge case in the recorded maximal runs (no API calls; reads agent records only).

Algorithm 1 / Policy.choose: best = argmax ratio (ties to cheaper); stop if best.voc < eps ("no action has value");
stop if best.ratio < mu. Edge case at price mu: the run stops on the floor although some other affordable logged
candidate x has voc(x) >= eps and ratio(x) >= mu (so it clears both thresholds).
Each recorded step logs the top-8 candidates by ratio (engine._run_policy), so for mu > 0 the log is complete
whenever the 8th logged ratio is below mu; for mu = 0 a full list leaves lower-ratio candidates unlogged.
"""
import json, glob, os, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "..", "runs", "live_20261018", "")
OUT_DIR = os.path.join(HERE, "..", "..", "results", "checks")
EPS = 0.002
CAP_USD = 0.20
SETS = {
    "E1 (SAT-style orig.)": (["program_v3/e1_primary/agent"], {"mu*": 3.5827832703342866, "mu_D": 3.5827832703342866}),
    "SAT-style MA (apr+nov, new units)": (["program_v4/new_e1_mathmage_apr/agent", "program_v4/new_e1_mathmage_nov/agent"],
                                          {"mu*": 3.5827832703342866, "mu_D": 3.5827832703342866}),
    "E2 (open orig.)": (["program_open/e2/agent"], {"mu*": 420.30719218835964, "mu_D": 200.0}),
    "Open MA (apr+nov, new units)": (["program_v4/new_e2_mathmage_apr/agent", "program_v4/new_e2_mathmage_nov/agent"],
                                     {"mu*": 420.30719218835964, "mu_D": 200.0}),
    "2026 team, 4th wave": (["program_v6/sat26/fresh_mm/agent"], {"mu*": 23.14821768897697, "mu_D": 5.0}),
    "Open, 4th wave": (["program_v6/lane/fresh_mm/agent"], {"mu*": 420.30719218835964, "mu_D": 200.0}),
    "2026 team, 5th wave": (["program_v8/sat26/v8b_fresh_mm/agent", "program_v8/sat26/v8c_fresh_mm/agent"],
                            {"mu*": 23.14821768897697, "mu_D": 5.0}),
    "Open, 5th wave": (["program_v8/lane/v8b_fresh_mm/agent", "program_v8/lane/v8c_fresh_mm/agent"],
                       {"mu*": 420.30719218835964, "mu_D": 200.0}),
}


def steps_of(rec):
    meta = rec.get("meta") or {}
    return meta.get("anytime") or []


def analyse(paths, prices):
    out = Counter()
    examples = []
    stop_reasons = Counter()
    first_stop_reason = {name: Counter() for name in ["mu0"] + list(prices)}
    for folder in paths:
        files = sorted(glob.glob(os.path.join(RUNS, folder, "*.json")))
        for f in files:
            rec = json.load(open(f, encoding="utf-8"))
            if rec.get("condition") not in (None, "full"):
                out["skipped_condition"] += 1
                continue
            meta = rec.get("meta") or {}
            if float(meta.get("mu", 0.0)) != 0.0:
                out["not_maximal"] += 1
            steps = steps_of(rec)
            if not steps:
                out["no_steps"] += 1
                continue
            out["units"] += 1
            out["steps"] += len(steps)
            last = steps[-1]
            stop_reasons[last.get("stop_reason")] += 1
            # replay each price: walk the maximal run until the price would stop it
            for pname, mu in [("mu0", 0.0)] + list(prices.items()):
                for t, s in enumerate(steps):
                    cands = s.get("candidates") or []
                    chosen = s.get("chosen")
                    reason = s.get("stop_reason")
                    if chosen is not None:
                        best = chosen
                    else:
                        best = cands[0] if cands else None
                    if reason in ("action budget exhausted", "item cost budget exhausted", "call budget exhausted"):
                        first_stop_reason[pname][reason] += 1
                        break
                    if reason == "no action has value" or (best is not None and best["voc"] < EPS):
                        first_stop_reason[pname]["floor"] += 1
                        spent = s.get("cost_usd", 0.0)
                        qual = [c for c in cands if c["voc"] >= EPS and c["ratio"] >= mu
                                and spent + c["cost"] <= CAP_USD + 1e-12]
                        full = len(cands) >= 8
                        complete = (not full) or (mu > 0 and cands[-1]["ratio"] < mu)
                        out[f"{pname}:floor_stops"] += 1
                        if qual:
                            out[f"{pname}:edge"] += 1
                            if t == 0:
                                out[f"{pname}:edge_at_stage0"] += 1
                            if len(examples) < 6 and pname != "mu0":
                                examples.append({"file": os.path.basename(f), "price": pname, "step": t,
                                                 "best": {k: best[k] for k in ("label", "cost", "voc", "ratio")},
                                                 "qualifying": [{k: c[k] for k in ("label", "cost", "voc", "ratio")}
                                                                for c in qual][:3]})
                        elif not complete:
                            out[f"{pname}:undetermined"] += 1
                        break
                    if reason is None and chosen is None:
                        break
                    if best is not None and best["ratio"] < mu:
                        first_stop_reason[pname]["price"] += 1
                        break
                    if reason is not None:  # any other stop reason
                        first_stop_reason[pname][reason] += 1
                        break
                    out[f"{pname}:purchases"] += 1
    return out, stop_reasons, first_stop_reason, examples


if __name__ == "__main__":
    report = {}
    for name, (paths, prices) in SETS.items():
        out, reasons, firsts, ex = analyse(paths, prices)
        report[name] = {"counts": dict(out), "maximal_run_stop_reasons": dict(reasons),
                        "stops_by_price": {k: dict(v) for k, v in firsts.items()}, "examples": ex}
        print("=" * 10, name)
        print("  counts:", dict(out))
        print("  maximal-run final stop reasons:", dict(reasons))
        for k, v in firsts.items():
            print(f"  stops at {k}:", dict(v))
        for e in ex[:3]:
            print("  example:", e)
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(report, open(os.path.join(OUT_DIR, "floor_edge.json"), "w"), indent=1)
