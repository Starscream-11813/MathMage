"""Review follow-up analyses that need no new model calls (read-only; never dispatches a request).

    python analysis/v8_noncall.py --cache <file.pkl>            # build the unit cache once (~15 min), then analyse
    python analysis/v8_noncall.py --cache <file.pkl> --sections A,B
    python analysis/v8_noncall.py --build-only --cache <file.pkl>

Writes results/tables/v8_noncall.{json,md}. Every number is recomputed from the recorded runs with the paper's
estimators: per-unit outcomes come from the same loaders as analysis/acl_numbers.py, v6_results.py and v7_results.py, and
intervals use the family-clustered, crossed-seed bootstrap of analysis/v4_results.py (seed 0, paired macro differences;
p = 2 min(P(d<=0), P(d>=0))). Hint-trial intervals use v6's problem-clustered bootstrap (v6_results._cluster_mean).

  A  (W2)  SAT-style MathArena 2025-26 set split into the 123 April-2025 problems (before Claude Haiku 4.5's July-2025
           cutoff) and the 93 strictly post-cutoff problems; E1 split into its 63 post-cutoff problems and the rest.
           Every method's accuracy, mu* minus each baseline (unadjusted), the recorded Holm p where the contrast belonged
           to a prespecified family, and the interaction (lead on the newer subset minus lead on the older one).
  B  (W4)  Hint trial (wave-4 mechanism sweep): intention to treat within the hash-randomized 'strategic' level,
           'hint, else retry', block reasons, wrong-tutor block rate, delivered-only contrast (selected after assignment).
  C  (W1/W3) Calibration-free and voting rules at stage 0 on the six main-table sets: program first, the v7
           accuracy-weighted vote and Proposition 2's log-odds weighted vote (training accuracies; and fitted abilities),
           each against the stage-0 posterior and MathMage at mu*; sensitivity of the log-odds argmax to M.
  D  Adaptive debate: skip the revision round when stage 0 is unanimous (cost = stage 0), against always-debate and mu*.
  E  Cost-matched MathMage: for each baseline, the replayed price whose mean cost is closest to, without exceeding, the
     baseline's (maximal-run anytime prefixes; the price is chosen by cost, blind to correctness).
  F  Numbers the review asks to reconcile (ledger, 60.1/60.3, scale-study pools, SC@5 61.3/61.2, scaffold cost,
     43%/50%, bolding, program accuracy with and without abstentions).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))

import v6_results as V6R  # noqa: E402  (grading guard + cached bootstrap; must be imported first)
import v7_results as V7  # noqa: E402
import acl_numbers as AN  # noqa: E402
from mathmage.analysis.frontier import stop_index  # noqa: E402
from mathmage.grading.equiv import cluster  # noqa: E402

V4R, V5R, R = V6R.V4R, V6R.V5R, V6R.R
RUNS = R.RUNS
OUT_T = REPO / "results/tables"
SETS = ("E1", "sat216", "fresh26", "E2", "open1968", "fresh_open")
SET_LABEL = {"E1": "SAT-style original suite (E1, 237)", "sat216": "SAT-style MathArena 2025-26 (216)",
             "fresh26": "2026 team fresh set (187)", "E2": "open-weight original suite (E2, 580)",
             "open1968": "open-weight MathArena 2025-26 (1,968)", "fresh_open": "open-weight fresh set (1,496)"}
TEAM = {"E1": "sat", "sat216": "sat", "fresh26": "sat26", "E2": "open", "open1968": "open", "fresh_open": "open"}
STRICT93 = ("aime_2026", "hmmt_feb_2026", "hmmt_nov_2025")
APRIL123 = ("brumo_2025", "cmimc_2025", "smt_2025")
E1_POST63 = ("aime_2026", "hmmt_feb_2026")
E1_REST174 = ("aime_2024", "aime_2025", "tqa_phys")
TOOL = R.TOOL_PHASES
MEMBER_IDS = ("s0-0", "s0-1", "s0-2")


# ----------------------------------------------------------------------------- loading and the unit cache
def load_sets():
    """Per-unit outcomes of every method on the six main-table sets (as acl_numbers / v6 / v7 build them)."""
    reg = V6R.Registry6()
    old = AN.assemble()                                   # first three waves: MathMage + vote/SC/USC/debate/MoA
    rules = V7.rule_sets(reg)                             # raw MathMage rows of every main-table set
    sets = {}
    for key in ("E1", "sat216", "E2", "open1968"):
        team, rows, _ = rules[key]
        methods = dict(old[key][1])
        methods.update(V7.rule_rows(rows, reg, V7.training_weights(team)))   # program first, accuracy-weighted vote
        sets[key] = {"team": team, "rows": rows, "methods": methods}
    sets["E2"]["methods"]["SC@5 (pooled seeds, AIME only)"] = old["E2_aime_sc"][1]["SC"]
    for key, package in (("fresh26", "sat26"), ("fresh_open", "lane")):
        team, rows, methods = rules[key]
        methods = dict(methods)
        methods.update(V7.rule_rows(rows, reg, V7.training_weights(team)))
        g = lambda job: V7.graded7(package, job)           # noqa: E731
        methods["USC + program"] = V4R.usc_outcomes(g("fresh_usc_p"))
        methods["MoA + program"] = V5R.moa_outcomes(g("fresh_moa_p"))
        methods["debate + program"] = V4R.debate_outcomes(g("fresh_debate_p"), reg)
        sets[key] = {"team": team, "rows": rows, "methods": methods}
    return sets


def memo_state():
    return {"memo": dict(V6R.GUARD._MEMO), "kind": dict(V6R.GUARD._KIND), "parse": dict(V6R.GUARD._PARSE_MEMO)}


def restore_memo(state):
    V6R.GUARD._MEMO.update(state.get("memo", {}))
    V6R.GUARD._KIND.update(state.get("kind", {}))
    V6R.GUARD._PARSE_MEMO.update(state.get("parse", {}))


def load(cache):
    """The six sets' units, from the pickle cache when present (the grading memo is restored beside them)."""
    cache = Path(cache) if cache else None
    memo_path = cache.with_suffix(".memo.pkl") if cache else None
    if cache and cache.exists():
        with open(cache, "rb") as fh:
            sets = pickle.load(fh)
        if memo_path.exists():
            with open(memo_path, "rb") as fh:
                restore_memo(pickle.load(fh))
        return sets
    started = time.time()
    sets = load_sets()
    print(f"loaded the six sets in {time.time() - started:.0f} s", flush=True)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump(sets, fh, protocol=pickle.HIGHEST_PROTOCOL)
        save_memo(cache)
    return sets


def save_memo(cache):
    if cache:
        with open(Path(cache).with_suffix(".memo.pkl"), "wb") as fh:
            pickle.dump(memo_state(), fh, protocol=pickle.HIGHEST_PROTOCOL)


# ----------------------------------------------------------------------------- estimators and formatting
def summary(units, samples):
    return V6R.summarize(units, samples)            # macro, low, high, sd (bootstrap SE), cost, n, by_benchmark


def contrast(left, right, samples):
    return AN.contrast(left, right, samples)        # left - right: estimate, sd, low, high, p, n, wins, losses


def subset(units, benchmarks):
    return [u for u in units if u["benchmark"] in benchmarks]


def interaction(left, right, newer, older, samples):
    """(left - right on the newer benchmarks) - (left - right on the older ones), paired by unit.

    Each paired difference is scaled by +B/B_newer or -B/B_older (B benchmarks in all), so that the paper's macro
    bootstrap of the scaled differences returns the difference of the two macro leads; every draw resamples both
    subsets (their strata are disjoint), so the interval is that of the interaction."""
    index = {(r["item_id"], r["seed"]): r for r in right}
    rows = [{**r, "d": r["final_correct"] - index[(r["item_id"], r["seed"])]["final_correct"]}
            for r in left if (r["item_id"], r["seed"]) in index and r["benchmark"] in newer + older]
    present_new = {r["benchmark"] for r in rows if r["benchmark"] in newer}
    present_old = {r["benchmark"] for r in rows if r["benchmark"] in older}
    if not present_new or not present_old:
        return None
    total = len(present_new) + len(present_old)
    for r in rows:
        r["wd"] = r["d"] * (total / len(present_new) if r["benchmark"] in present_new else -total / len(present_old))
    estimate, draws = V4R.bootstrap(rows, "wd", samples)
    lo, hi = np.quantile(draws, [.025, .975])
    p = float(min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))
    return {"estimate": estimate, "sd": float(np.std(draws, ddof=1)), "low": float(lo), "high": float(hi), "p": p,
            "n": len(rows)}


def fa(s):
    return "--" if not s else f"{100 * s['macro']:.1f} [{100 * s['low']:.1f}, {100 * s['high']:.1f}]"


def fsd(s):
    return "--" if not s else f"{100 * s['macro']:.1f} ± {100 * s['sd']:.1f}"


def fc(c):
    return "--" if not c else f"{100 * c['estimate']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}]"


def fp(p):
    if p is None:
        return "--"
    return "<.0005" if p == 0 else f"{p:.3f}"


def fr(r):
    """A clustered rate or difference from V6R._cluster_mean."""
    return "--" if not r else f"{100 * r['mean']:.1f} [{100 * r['low']:.1f}, {100 * r['high']:.1f}]"


def frd(r):
    return "--" if not r else f"{100 * r['mean']:+.1f} [{100 * r['low']:+.1f}, {100 * r['high']:+.1f}]"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines + [""]


def is_baseline(name):
    return name not in ("mu*",) and "oracle" not in name


# ----------------------------------------------------------------------------- A. W2: newer vs older problems
def recorded_holm():
    """Holm-adjusted p of the prespecified contrasts that fall on these subsets (v4 H3 SAT-93; v5 H6 April-123)."""
    v4 = json.loads((OUT_T / "v4_summary.json").read_text(encoding="utf-8"))
    v5 = json.loads((OUT_T / "v5_summary.json").read_text(encoding="utf-8"))
    rename = {"SC@10 (DeepSeek-V3)": "SC"}
    strict = {rename.get(k[len("mu* vs "):], k[len("mu* vs "):]): ("v4 H3 (16-contrast family)", c.get("holm_p"))
              for k, c in v4["H3"]["e1"]["contrasts"].items() if c}
    april = {rename.get(k[len("mu* vs "):], k[len("mu* vs "):]): ("v5 H6 (9-contrast family)", c.get("holm_p"))
             for k, c in v5["H6"]["contrasts"].items() if c}
    e1 = {rename.get(k[len("mu* vs "):], k[len("mu* vs "):]): ("v4 H1 (16-contrast family)", c.get("holm_p"))
          for k, c in v4["H1"]["contrasts"].items() if c}
    e1["MoA"] = ("v5 H8 (9-contrast family)", v5["H8"]["E1"]["contrasts"]["mu* vs MoA"].get("holm_p"))
    return {"strict93": strict, "april123": april, "E1": e1}


def section_a(sets, rules, samples):
    holm_rec = recorded_holm()
    out = {"blocks": {}, "interactions": {}}
    plan = {"sat216": ("sat216", (("strict93", STRICT93, "93 strictly post-cutoff (AIME 2026, HMMT Feb 2026, HMMT Nov 2025)"),
                                  ("april123", APRIL123, "123 April-2025 (BRUMO, CMIMC, SMT 2025)"))),
            "E1": ("E1", (("E1_post63", E1_POST63, "63 post-cutoff (AIME 2026, HMMT Feb 2026)"),
                          ("E1_rest174", E1_REST174, "174 older (AIME 2024, AIME 2025, TheoremQA)")))}
    for parent, (key, parts) in plan.items():
        methods = dict(sets[key]["methods"])
        methods.update({k: v for k, v in rules[key].items() if k.startswith("log-odds")})
        for name, benches, label in parts:
            sub = {m: subset(u, benches) for m, u in methods.items() if subset(u, benches)}
            mu = sub["mu*"]
            acc = {m: summary(u, samples) for m, u in sub.items()}
            cons = {}
            for m, u in sub.items():
                if not is_baseline(m) or m.startswith("SC@5"):
                    continue
                c = contrast(mu, u, samples)
                rec = holm_rec.get(name, {}).get(m)
                if c:
                    c["recorded_holm"] = {"family": rec[0], "holm_p": rec[1]} if rec else None
                cons[m] = c
            out["blocks"][name] = {"label": label, "set": key, "n_units": len(mu), "methods": acc, "mu_star_minus": cons}
            V6R._BOOT_CACHE.clear()
        (new_name, new_b, _), (old_name, old_b, _) = parts
        inter = {}
        for m, u in methods.items():
            if is_baseline(m) and not m.startswith("SC@5") and subset(u, new_b) and subset(u, old_b):
                inter[m] = interaction(methods["mu*"], u, new_b, old_b, samples)
                lead_new = out["blocks"][new_name]["mu_star_minus"][m]["estimate"]
                lead_old = out["blocks"][old_name]["mu_star_minus"][m]["estimate"]
                assert abs(inter[m]["estimate"] - (lead_new - lead_old)) < 1e-9, (m, inter[m], lead_new, lead_old)
        out["interactions"][parent] = {"newer": new_name, "older": old_name, "contrasts": inter}
        V6R._BOOT_CACHE.clear()
    # Exposure check on the 216: the April-2025 contests predate only Claude Haiku 4.5's cutoff, so pre-cutoff exposure
    # would show as Haiku's margin over the other authors shrinking on the 93 (a negative difference-in-differences).
    sat = sets["sat216"]["methods"]
    authors = ["Claude Haiku 4.5", "o3-mini (low)", "DeepSeek-V3", "program"]
    out["exposure_check"] = {f"{a} - {b}": interaction(sat[a], sat[b], STRICT93, APRIL123, samples)
                             for a, b in itertools.combinations(authors, 2)}
    V6R._BOOT_CACHE.clear()
    return out


# ----------------------------------------------------------------------------- B. W4: the hint trial
REASONS = {"hint exceeds 120 words": "length", "hint contains a candidate final answer": "answer filter",
           "explicit answer marker": "marker"}


def mech_arms(package):
    """Per recorded state: the graded arms joined with their agent-side hint events and per-phase call costs."""
    root = RUNS / "program_v6" / package / "mech"
    states = []
    for path in sorted((root / "graded").glob("*.json")):
        g = json.loads(path.read_text(encoding="utf-8"))
        a = json.loads((root / "agent" / path.name).read_text(encoding="utf-8"))
        if len(a["arms"]) != len(g["arms"]):
            raise ValueError(f"{path.name}: graded and agent arms differ")
        arms = []
        for ga, aa in zip(g["arms"], a["arms"]):
            if ga["arm"] != aa["arm"]:
                raise ValueError(f"{path.name}: arm order differs")
            hint = next((t for t in aa["trace"] if t.get("event") == "mech_hint"), None)
            by_phase = defaultdict(float)
            for c in aa.get("calls", []):
                by_phase[c.get("phase")] += float(c.get("resource_cost_usd") or 0)
            arms.append({"arm": ga["arm"], "correct": bool(ga["new_correct"] and ga["new_correct"][0]),
                         "answered": bool(ga["new_correct"]), "cost": float(ga["resource_cost_usd"]),
                         "by_phase": dict(by_phase),
                         "delivered": bool(hint and hint.get("delivered")),
                         "reasons": list((hint.get("structural") or {}).get("reasons") or []) if hint else [],
                         "leak": bool(hint and hint.get("answer_leak_filtered")),
                         "words": len(hint["hint"].split()) if hint and hint.get("hint") else None})
        states.append({"item_id": g["item_id"], "seed": int(g["seed"]), "family": g["family_id"],
                       "member_correct": list(g["stage0_member_correct"]), "arms": arms})
    return states


def hint_units(states):
    """One unit per initially wrong member (rescue arms) and per initially right member given a wrong tutor's hint."""
    wrong, harm = [], []
    for st in states:
        for s, ok in enumerate(st["member_correct"]):
            arms = {}
            for arm in st["arms"]:
                spec = arm["arm"]
                if spec["kind"] == "sample" and spec["member"] == s:
                    arms[f"fresh{spec['k']}"] = arm
                elif spec["kind"] == "placebo" and spec["solver"] == s:
                    arms["placebo"] = arm
                elif (spec["kind"] == "hint" and spec["solver"] == s
                      and V6R.hint_arm_valid(spec, st["member_correct"])):     # labels the audited grades keep
                    arms[spec["arm"]] = {**arm, "level": spec["level"], "tutor": spec["tutor"]}
            unit = {"family": st["family"], "item_id": st["item_id"], "seed": st["seed"], "member": s, "arms": arms}
            (harm if ok else wrong).append(unit)
    return wrong, harm


def section_b(draws):
    cm = V6R._cluster_mean
    out = {}
    for package, label in (("sat26", "2026 team"), ("lane", "open-weight team")):
        states = mech_arms(package)
        wrong, harm = hint_units(states)
        right_units = [u for u in wrong if "right" in u["arms"] and "fresh1" in u["arms"]]

        def diff(units, a, b):
            return cm([float(f(u, a)) - float(f(u, b)) for u in units], [u["family"] for u in units], draws)

        def f(u, key):
            if key == "her":                    # hint, else retry: the hint's outcome if delivered, else a fresh attempt
                h = u["arms"]["right"]
                return h["correct"] if h["delivered"] else u["arms"]["fresh1"]["correct"]
            return u["arms"][key]["correct"]

        def rate(units, key):
            return cm([float(f(u, key)) for u in units], [u["family"] for u in units], draws)

        def cost(units, key, audit=True):
            vals = []
            for u in units:
                if key == "her":
                    h = u["arms"]["right"]
                    c = h["cost"] - (0.0 if audit else h["by_phase"].get("mech_hint_audit", 0.0))
                    vals.append(c + (0.0 if h["delivered"] else u["arms"]["fresh1"]["cost"]))
                elif key == "right":
                    h = u["arms"]["right"]
                    vals.append(h["cost"] - (0.0 if audit else h["by_phase"].get("mech_hint_audit", 0.0)))
                else:
                    vals.append(u["arms"][key]["cost"])
            return float(np.mean(vals))

        def block(units):
            if not units:
                return None
            fresh_cost = cost(units, "fresh1")
            return {"n": len(units), "clusters": len({u["family"] for u in units}),
                    "delivered": rate_flag(units, "right", "delivered"),
                    "fresh (k=1)": rate(units, "fresh1"), "right hint (ITT)": rate(units, "right"),
                    "hint, else retry": rate(units, "her"),
                    "right hint - fresh (ITT)": diff(units, "right", "fresh1"),
                    "hint, else retry - fresh": diff(units, "her", "fresh1"),
                    "cost_usd": {"fresh (k=1)": fresh_cost, "right hint (with audit)": cost(units, "right"),
                                 "right hint (no audit)": cost(units, "right", audit=False),
                                 "hint, else retry (with audit)": cost(units, "her"),
                                 "hint, else retry (no audit)": cost(units, "her", audit=False)},
                    "cost_ratio_her_vs_fresh": {"with audit": cost(units, "her") / fresh_cost,
                                                "no audit": cost(units, "her", audit=False) / fresh_cost}}

        def rate_flag(units, key, flag):
            return cm([float(u["arms"][key][flag]) for u in units], [u["family"] for u in units], draws)

        res = {"label": label, "states": len(states), "wrong_members": len(wrong), "right_tutor_units": len(right_units)}
        res["all levels"] = block(right_units)
        res["by level"] = {lv: block([u for u in right_units if u["arms"]["right"]["level"] == lv])
                           for lv in sorted({u["arms"]["right"]["level"] for u in right_units})}
        delivered = [u for u in right_units if u["arms"]["right"]["delivered"]]
        strategic_del = [u for u in delivered if u["arms"]["right"]["level"] == "strategic"]
        res["delivered only (selected after assignment)"] = {
            "all levels": {"n": len(delivered), "right hint - fresh": diff(delivered, "right", "fresh1"),
                           "right hint": rate(delivered, "right"), "fresh (k=1)": rate(delivered, "fresh1")},
            "strategic": {"n": len(strategic_del), "right hint - fresh": diff(strategic_del, "right", "fresh1"),
                          "right hint": rate(strategic_del, "right"), "fresh (k=1)": rate(strategic_del, "fresh1")}}
        # block reasons over every offered hint arm
        tallies = {}
        for arm_kind in ("right", "wrong", "harm"):
            arms = [u["arms"][arm_kind] for u in (harm if arm_kind == "harm" else wrong) if arm_kind in u["arms"]]
            fams = [u["family"] for u in (harm if arm_kind == "harm" else wrong) if arm_kind in u["arms"]]
            blocked = [a for a in arms if not a["delivered"]]
            reason_sets = [frozenset(REASONS.get(r, r) for r in a["reasons"]) | ({"answer filter"} if a["leak"] else set())
                           for a in blocked]
            exclusive = Counter(" + ".join(sorted(s)) if s else "(none recorded)" for s in reason_sets)
            tallies[arm_kind] = {
                "offered": len(arms), "delivered": sum(a["delivered"] for a in arms), "blocked": len(blocked),
                "block_rate": cm([float(not a["delivered"]) for a in arms], fams, draws),
                "any length": sum("length" in s for s in reason_sets),
                "any answer filter": sum("answer filter" in s for s in reason_sets),
                "any marker": sum("marker" in s for s in reason_sets),
                "exclusive": dict(exclusive.most_common())}
            levels = defaultdict(lambda: [0, 0])
            src = [u for u in (harm if arm_kind == "harm" else wrong) if arm_kind in u["arms"]]
            for u in src:
                lv = u["arms"][arm_kind]["level"]
                levels[lv][0] += 1
                levels[lv][1] += int(u["arms"][arm_kind]["delivered"])
            tallies[arm_kind]["by level"] = {lv: {"offered": n, "delivered": d, "delivery_rate": d / n}
                                             for lv, (n, d) in sorted(levels.items())}
        res["block reasons"] = tallies
        res["harm (wrong tutor's hint on a right member)"] = {
            "offered": len([u for u in harm if "harm" in u["arms"]]),
            "flip to wrong, ITT": cm([float(u["arms"]["harm"]["delivered"] and not u["arms"]["harm"]["correct"])
                                      for u in harm if "harm" in u["arms"]],
                                     [u["family"] for u in harm if "harm" in u["arms"]], draws)}
        out[package] = res
    return out


def write_b(b):
    lines = ["## B. W4: the hint trial (wave-4 mechanism sweep)", "",
             "Unit: an initially wrong member with a right tutor available (hash-drawn tutor and hint level). Rates and "
             "paired differences (points) with 95% problem-clustered bootstrap intervals. ITT counts a blocked hint as "
             "no rescue. 'Hint, else retry' takes the hint's outcome when the screen delivered it and the same member's "
             "fresh attempt (k = 1) otherwise. Cost ratio: mean cost per unit of 'hint, else retry' / one fresh attempt; "
             "'no audit' drops the trial-only residual-audit call (the deployed screen is structural only).", ""]
    rows = []
    for package, res in b.items():
        for level, blk in [("all levels", res["all levels"])] + list(res["by level"].items()):
            if not blk:
                continue
            rows.append([res["label"], level, blk["n"], fr(blk["delivered"]), fr(blk["fresh (k=1)"]),
                         fr(blk["right hint (ITT)"]), frd(blk["right hint - fresh (ITT)"]), fr(blk["hint, else retry"]),
                         frd(blk["hint, else retry - fresh"]),
                         f"{blk['cost_ratio_her_vs_fresh']['with audit']:.2f} / {blk['cost_ratio_her_vs_fresh']['no audit']:.2f}"])
    lines += table(["Team", "Hint level", "n", "Delivered %", "Fresh k=1 %", "Right hint ITT %", "ITT - fresh",
                    "Hint, else retry %", "HER - fresh", "Cost ratio HER/fresh (audit / no audit)"], rows)
    lines += ["Delivered right hints only (selected after assignment; not randomized):", ""]
    rows = []
    for package, res in b.items():
        for level, blk in res["delivered only (selected after assignment)"].items():
            rows.append([res["label"], level, blk["n"], fr(blk["fresh (k=1)"]), fr(blk["right hint"]),
                         frd(blk["right hint - fresh"])])
    lines += table(["Team", "Hint level", "n delivered", "Fresh k=1 %", "Right hint %", "Hint - fresh"], rows)
    lines += ["Why hints were blocked (every offered hint arm; reasons can co-occur):", ""]
    rows = []
    for package, res in b.items():
        for arm, t in res["block reasons"].items():
            excl = "; ".join(f"{k} {v}" for k, v in t["exclusive"].items())
            rows.append([res["label"], arm, t["offered"], t["delivered"], f"{t['blocked']} ({fr(t['block_rate'])}%)",
                         t["any length"], t["any answer filter"], t["any marker"], excl])
    lines += table(["Team", "Arm", "Offered", "Delivered", "Blocked (rate)", "Length > 120 words", "Answer filter",
                    "Answer marker", "Exclusive combinations"], rows)
    rows = []
    for package, res in b.items():
        for arm, t in res["block reasons"].items():
            rows.append([res["label"], arm, "; ".join(f"{lv} {v['delivered']}/{v['offered']} "
                                                      f"({100 * v['delivery_rate']:.0f}%)" for lv, v in t["by level"].items())])
    lines += ["Delivery by hint level (levels were drawn by hash before outcomes):", ""]
    lines += table(["Team", "Arm", "Delivered / offered by level"], rows)
    h = {res["label"]: res["harm (wrong tutor's hint on a right member)"] for res in b.values()}
    lines += ["Harm arm (a wrong tutor's hint to an initially right member; flip to wrong, ITT): " +
              "; ".join(f"{k}: {fr(v['flip to wrong, ITT'])}% of {v['offered']}" for k, v in h.items()), ""]
    return lines


# ----------------------------------------------------------------------------- C. W1/W3: stage-0 voting rules
M_PRIMARY = 100
M_GRID = (2, 3, 4, 5, 6, 8, 10, 20, 50, 100, 1000, 10 ** 6)
ARTIFACT = {"sat": R.STUDIES[0].artifact, "open": R.STUDIES[1].artifact, "sat26": V6R.SAT26.artifact}


def stage0_pools(rows, registry):
    """Per unit: the valid stage-0 answers in v7's order (members in roster order, then the program), clustered once."""
    pools = []
    for row in rows:
        stage0 = sorted((c for c in row["_candidates"] if c["id"].startswith("s0-")),
                        key=lambda c: (V7.author(c) == "tool", c["id"]))
        grades = row["candidate_grades"]
        pool = [c for c in stage0 if c.get("valid", True) and c.get("answer") is not None]
        labels = cluster([c["answer"] for c in pool], registry[row["item_id"]].answer_format) if pool else []
        cost = sum(R.call_cost(row, "stage0", f"member={i}") for i in range(3)) + R.call_cost(row, "verify_forward")
        pools.append({"authors": [V7.author(c) for c in pool], "labels": list(labels),
                      "correct": [bool(grades.get(c["id"], {}).get("correct")) for c in pool], "cost": cost})
    return pools


def weighted_pick(pool, weight):
    """v7's rule: the cluster with the largest summed weight, ties to the earlier cluster."""
    if not pool["labels"]:
        return False, None
    score = defaultdict(float)
    for a, lab in zip(pool["authors"], pool["labels"]):
        score[lab] += weight(a)
    top = max(score, key=lambda lab: (score[lab], -pool["labels"].index(lab)))
    return any(ok for ok, lab in zip(pool["correct"], pool["labels"]) if lab == top), top


def log_odds(p, M):
    return math.log((M - 1) * p / (1 - p))


def rule_units(sets, registry):
    """Proposition 2's log-odds vote (training accuracies; fitted abilities) and its sensitivity to M, per set."""
    from mathmage.team.posterior import PosteriorParams
    weights = {team: V7.training_weights(team) for team in ("sat", "open", "sat26")}
    thetas = {}
    for team, path in ARTIFACT.items():
        params = PosteriorParams.from_dict(json.loads(Path(path).read_text(encoding="utf-8"))["posterior_params"])
        thetas[team] = params
    units, sensitivity, checks = {}, {}, {}
    for key in SETS:
        team, rows = sets[key]["team"], sets[key]["rows"]
        w = weights[team]
        pools = stage0_pools(rows, registry)
        p_train = {a: v["weight"] for a, v in w.items()}
        picks = {}
        for M in M_GRID:
            picks[M] = [weighted_pick(pl, lambda a, M=M: log_odds(p_train[a], M)) for pl in pools]
        theta_picks = [weighted_pick(pl, lambda a: math.log(M_PRIMARY - 1) + thetas[team].agent(a).theta) for pl in pools]
        linear = [weighted_pick(pl, lambda a: p_train[a]) for pl in pools]
        units[key] = {
            f"log-odds vote (training p, M={M_PRIMARY})": [R.base(r, float(ok), pl["cost"]) for r, pl, (ok, _) in
                                                          zip(rows, pools, picks[M_PRIMARY])],
            f"log-odds vote (fitted theta, M={M_PRIMARY})": [R.base(r, float(ok), pl["cost"]) for r, pl, (ok, _) in
                                                            zip(rows, pools, theta_picks)]}
        ref = [t for _, t in picks[M_PRIMARY]]
        sensitivity[key] = {str(M): {"picks_differing_from_M100": sum(t != r for (_, t), r in zip(picks[M], ref)),
                                     "micro_accuracy": float(np.mean([ok for ok, _ in picks[M]]))} for M in M_GRID}
        v7_units = sets[key]["methods"]["accuracy-weighted vote"]
        lin_ok = [float(ok) for ok, _ in linear]
        checks[key] = {"linear_rule_reproduces_v7": all(abs(a - float(u["final_correct"])) < 1e-12
                                                         for a, u in zip(lin_ok, v7_units)),
                       "log_odds_M100_vs_linear_picks_differing": sum(t != r for (_, t), r in zip(linear, ref)),
                       "log_odds_theta_vs_training_picks_differing": sum(t != r for (_, t), r in zip(theta_picks, ref)),
                       "units": len(rows)}
    fitted = {team: {a: params.agent(a).theta for a in weights[team]} for team, params in thetas.items()}
    return units, sensitivity, checks, weights, fitted


def section_c(sets, rules, sensitivity, checks, weights, thetas, samples):
    out = {"weights": {t: {a: {**v, "log_odds_weight_M100": log_odds(v["weight"], M_PRIMARY), "theta": thetas[t].get(a)}
                           for a, v in w.items()} for t, w in weights.items()},
           "sensitivity_to_M": sensitivity, "checks": checks, "sets": {}}
    names = ["program first", "accuracy-weighted vote", f"log-odds vote (training p, M={M_PRIMARY})",
             f"log-odds vote (fitted theta, M={M_PRIMARY})", "weighted vote + program", "vote + program", "vote"]
    for key in SETS:
        m = {**sets[key]["methods"], **rules[key]}
        acc = {n: summary(m[n], samples) for n in names + ["posterior", "mu*", "maximal"] if m.get(n)}
        cons = {}
        for n in names:
            if m.get(n):
                cons[n] = {"posterior - rule": contrast(m["posterior"], m[n], samples),
                           "mu* - rule": contrast(m["mu*"], m[n], samples)}
        out["sets"][key] = {"methods": acc, "contrasts": cons}
        V6R._BOOT_CACHE.clear()
    # Post hoc pooled view: every distinct unit of the three teams (E1/sat216 share 63 problems and E2/open1968 share
    # AIME 2025; each shared unit enters once), each team's contests as separate macro cells (V5R.tag), families
    # resampled jointly across teams as in v5's S5.
    def pooled(name):
        seen, units = set(), []
        for key in SETS:
            m = {**sets[key]["methods"], **rules[key]}
            for u in V5R.tag(m[name], TEAM[key]):
                k = (u["item_id"], u["seed"])
                if k not in seen:
                    seen.add(k)
                    units.append(u)
        return units
    post, mu = pooled("posterior"), pooled("mu*")
    out["pooled"] = {"n_units": len(mu), "cells": len({u["benchmark"] for u in mu}), "contrasts": {}}
    for n in names[:4]:
        rule = pooled(n)
        out["pooled"]["contrasts"][n] = {"posterior - rule": contrast(post, rule, samples),
                                         "mu* - rule": contrast(mu, rule, samples)}
    V6R._BOOT_CACHE.clear()
    return out


def write_c(c):
    lines = ["## C. W1/W3: calibration-free and voting rules at stage 0", "",
             f"Log-odds vote: Proposition 2's weights w = log((M-1)p/(1-p)), M = {M_PRIMARY}; p = Laplace-smoothed "
             "training accuracy (k+1)/(n+2) on each team's 16 training problems (the v7 weights), or p = sigmoid(theta) "
             "from the frozen fit (difficulty at its mean). Contrasts are paired macro differences (points), unadjusted.", ""]
    rows = []
    for t, w in c["weights"].items():
        rows.append([t, "; ".join(f"{a} p={v['weight']:.3f} ({v['correct']}/{v['answered']}), w={v['log_odds_weight_M100']:.3f}, "
                                  f"theta={v['theta']:+.2f}" if v.get("theta") is not None else
                                  f"{a} p={v['weight']:.3f}" for a, v in w.items())])
    lines += table(["Team", "Authors: training p, log-odds weight (M=100), fitted theta"], rows)
    rows = []
    for key, sens in c["sensitivity_to_M"].items():
        rows.append([key] + [sens[str(M)]["picks_differing_from_M100"] for M in M_GRID] +
                    [c["checks"][key]["log_odds_M100_vs_linear_picks_differing"],
                     c["checks"][key]["log_odds_theta_vs_training_picks_differing"],
                     "yes" if c["checks"][key]["linear_rule_reproduces_v7"] else "NO"])
    lines += ["Sensitivity of the log-odds argmax to M (units whose picked cluster differs from M = 100):", ""]
    lines += table(["Set"] + [f"M={M:g}" for M in M_GRID] + ["vs v7 linear weights", "fitted theta vs training p",
                                                           "v7 rule reproduced"], rows)
    rows = []
    for key, s in c["sets"].items():
        for n, t in s["methods"].items():
            con = s["contrasts"].get(n)
            rows.append([key, n, fsd(t), fa(t), f"{1000 * t['cost']:.2f}",
                         (fc(con["posterior - rule"]) + f", p {fp(con['posterior - rule']['p'])}") if con else "",
                         (fc(con["mu* - rule"]) + f", p {fp(con['mu* - rule']['p'])}") if con else ""])
    lines += table(["Set", "Method", "Acc ± SE", "95% CI", "$ per 1k", "posterior - rule", "mu* - rule"], rows)
    if c.get("pooled"):
        pl = c["pooled"]
        lines += [f"Post hoc pooled view ({pl['n_units']} distinct units of the three teams, {pl['cells']} contest cells "
                  "weighted equally; shared units enter once):", ""]
        lines += table(["Rule", "posterior - rule", "mu* - rule"],
                       [[n, fc(v["posterior - rule"]) + f", p {fp(v['posterior - rule']['p'])}",
                         fc(v["mu* - rule"]) + f", p {fp(v['mu* - rule']['p'])}"] for n, v in pl["contrasts"].items()])
    return lines


# ----------------------------------------------------------------------------- D. adaptive debate
DEBATE_JOBS = {
    "E1": [("program_v4/e1_debate", None)],
    "sat216": [("program_v4/e1_debate", ("aime_2026", "hmmt_feb_2026")), ("program_v4/new_e1_debate_nov", None),
               ("program_v5/apr_e1_debate", None)],
    "E2": [("program_v4/e2_debate", None)],
    "open1968": [("program_v4/e2_debate", ("aime_2025",)), ("program_v4/new_e2_debate_nov", None),
                 ("program_v5/apr_e2_debate", None)],
    "fresh26": [("program_v6/sat26/fresh_debate", None)],
    "fresh_open": [("program_v6/lane/fresh_debate", None)]}
DEBATE_P_JOBS = {"fresh26": "program_v7/sat26/fresh_debate_p", "fresh_open": "program_v7/lane/fresh_debate_p"}


def debate_records(job, benchmarks):
    out = []
    for path in sorted((RUNS / job / "graded").glob("*.json")):
        g = json.loads(path.read_text(encoding="utf-8"))
        if benchmarks and g["benchmark"] not in benchmarks:
            continue
        a = json.loads((RUNS / job / "agent" / path.name).read_text(encoding="utf-8"))
        out.append((g, a))
    return out


def adaptive_debate(records, registry, with_program, mm_rows):
    """Skip the revision round when stage 0 is unanimous (all three members answer, one cluster; with the program,
    its answer must agree too when it gives one): the outcome is then stage 0's, at stage 0's cost."""
    stage0_of = {(r["item_id"], int(r.get("seed", 0))): r for r in mm_rows}
    always, adaptive, stats = [], [], Counter()
    for g, a in records:
        fmt = registry[g["item_id"]].answer_format
        answers = list(a["stage0_answers"])
        program = a.get("program_answer") if with_program else None
        pool = [x for x in answers + ([program] if program else []) if x]
        labels = cluster(pool, fmt) if pool else []
        unanimous = len(answers) == 3 and all(answers) and len(set(labels)) == 1
        deb = V4R.plurality([s["answer"] for s in g["samples"]], [s["correct"] for s in g["samples"]], fmt)
        always.append(V4R.unit(g, deb, g["resource_cost_usd"]))
        mm = stage0_of.get((g["item_id"], int(g["seed"])))
        if mm is not None:                       # the debate's stage 0 is MathMage's own: check answers and grades
            same = [c.get("answer") for c in sorted((c for c in mm["_candidates"] if c["id"] in MEMBER_IDS),
                                                    key=lambda c: c["id"])]
            stats["stage0_answers_match_mathmage"] += same == answers
            stats["stage0_compared"] += 1
        if unanimous:
            cost = float(a["stage0_cost_usd"]) + (float(a.get("program_cost_usd") or 0.0) if with_program else 0.0)
            ok = any(bool(x) for x in g["stage0_correct"])
            adaptive.append(V4R.unit(g, ok, cost))
            stats["skipped"] += 1
            stats["skipped_stage0_correct"] += ok
            stats["skipped_debate_correct_sum"] += deb
            stats["skipped_revision_changed_outcome"] += abs(deb - float(ok)) > 1e-9
        else:
            adaptive.append(always[-1])
        stats["n"] += 1
    return always, adaptive, dict(stats)


def section_d(sets, registry, samples):
    out = {}
    for key in SETS:
        records = sum((debate_records(job, b) for job, b in DEBATE_JOBS[key]), [])
        variants = [("debate", records, False)]
        if key in DEBATE_P_JOBS:
            variants.append(("debate + program", debate_records(DEBATE_P_JOBS[key], None), True))
        mm = sets[key]["methods"]["mu*"]
        res = {}
        for name, recs, with_program in variants:
            always, adaptive, stats = adaptive_debate(recs, registry, with_program, sets[key]["rows"])
            reference = sets[key]["methods"][name]
            ref_macro = V4R.macro_accuracy(reference)
            res[name] = {"stats": stats,
                         "reproduces_table_value": abs(V4R.macro_accuracy(always) - ref_macro) < 1e-9 and len(always) == len(reference),
                         "always": summary(always, samples), "adaptive": summary(adaptive, samples),
                         "mu*": summary(mm, samples),
                         "adaptive - always": contrast(adaptive, always, samples),
                         "mu* - adaptive": contrast(mm, adaptive, samples),
                         "mu* - always": contrast(mm, always, samples),
                         "cost_share_adaptive_over_always": float(np.mean([u["cost_usd"] for u in adaptive]) /
                                                                  np.mean([u["cost_usd"] for u in always]))}
            res[name]["mu*_cost_over_adaptive"] = res[name]["mu*"]["cost"] / res[name]["adaptive"]["cost"]
        out[key] = res
        V6R._BOOT_CACHE.clear()
    return out


def write_d(d):
    lines = ["## D. Adaptive debate: skip the revision round when stage 0 is unanimous", "",
             "Unanimous = all three members answered and their answers form one cluster (for debate + program, the "
             "program's answer must agree too whenever it gave one). A skipped unit keeps stage 0's answer at stage 0's "
             "cost (plus the program for debate + program). Paired differences in points (unadjusted).", ""]
    rows = []
    for key, res in d.items():
        for name, r in res.items():
            s = r["stats"]
            rows.append([key, name, f"{s['skipped']}/{s['n']} ({100 * s['skipped'] / s['n']:.0f}%)",
                         fa(r["always"]), f"{1000 * r['always']['cost']:.2f}", fa(r["adaptive"]),
                         f"{1000 * r['adaptive']['cost']:.2f}",
                         fc(r["adaptive - always"]) + f", p {fp(r['adaptive - always']['p'])}",
                         fa(r["mu*"]), f"{1000 * r['mu*']['cost']:.2f}",
                         fc(r["mu* - adaptive"]) + f", p {fp(r['mu* - adaptive']['p'])}",
                         f"{r['always']['cost'] / r['mu*']['cost']:.2f} -> {r['adaptive']['cost'] / r['mu*']['cost']:.2f}",
                         "yes" if r["reproduces_table_value"] else "NO"])
    lines += table(["Set", "Debate", "Skipped", "Always-debate acc", "$/1k", "Adaptive acc", "$/1k",
                    "Adaptive - always", "mu* acc", "$/1k", "mu* - adaptive", "Debate cost / mu* cost (always -> adaptive)",
                    "Always = table"], rows)
    rows = []
    for key, res in d.items():
        for name, r in res.items():
            s = r["stats"]
            if s.get("skipped"):
                rows.append([key, name, s["skipped"], f"{100 * s['skipped_stage0_correct'] / s['skipped']:.1f}",
                             f"{100 * s['skipped_debate_correct_sum'] / s['skipped']:.1f}",
                             s.get("skipped_revision_changed_outcome", 0),
                             f"{s.get('stage0_answers_match_mathmage', 0)}/{s.get('stage0_compared', 0)}"])
    lines += ["On the skipped (unanimous) units: stage-0 accuracy vs what the revision round would have returned:", ""]
    lines += table(["Set", "Debate", "Units", "Stage 0 %", "After revision %", "Units whose outcome the revision changes",
                    "Debate stage 0 = MathMage stage 0"], rows)
    return lines


# ----------------------------------------------------------------------------- E. cost-matched MathMage
MATCH_BASELINES = {
    "E1": ["SC", "USC", "debate", "MoA"],
    "sat216": ["SC", "USC", "debate", "MoA"],
    "fresh26": ["SC@10 (DeepSeek-V3)", "SC@5 (GPT-5-mini)", "USC", "debate", "MoA", "USC + program", "MoA + program",
                "debate + program"],
    "E2": ["SC@5 (pooled seeds, AIME only)", "USC", "debate", "MoA"],
    "open1968": ["SC", "USC", "debate", "MoA"],
    "fresh_open": ["SC@5 (pooled seeds)", "USC", "debate", "MoA", "USC + program", "MoA + program", "debate + program"]}


def mm_units_at(rows, mu):
    out = []
    for r in rows:
        step = r["anytime"][stop_index(r["anytime"], mu)]
        out.append(R.base(r, float(bool(step["correct"])), step["cost_usd"]))
    return out


def mean_cost_at(rows, mu):
    return float(np.mean([r["anytime"][stop_index(r["anytime"], mu)]["cost_usd"] for r in rows]))


def matched_price(rows, target):
    """The smallest replayed threshold (largest mean cost) whose mean cost does not exceed ``target``."""
    mus = [0.0] + sorted({float(np.nextafter(s["chosen"]["ratio"], np.inf)) for r in rows for s in r["anytime"]
                          if s.get("chosen")})
    if mean_cost_at(rows, mus[-1]) > target:
        return None, mean_cost_at(rows, mus[-1])
    if mean_cost_at(rows, mus[0]) <= target:
        return mus[0], mean_cost_at(rows, mus[0])
    lo, hi = 0, len(mus) - 1                         # mean cost falls as mu rises; invariant: cost(hi) <= target
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mean_cost_at(rows, mus[mid]) <= target:
            hi = mid
        else:
            lo = mid
    return mus[hi], mean_cost_at(rows, mus[hi])


def section_e(sets, samples):
    out = {}
    for key in SETS:
        rows_all, methods = sets[key]["rows"], sets[key]["methods"]
        mu_star = float(json.loads(Path(ARTIFACT[sets[key]["team"]]).read_text(encoding="utf-8"))["mu_star"])
        res = {"mu_star": mu_star}
        for name in MATCH_BASELINES[key]:
            base = methods.get(name)
            if not base:
                continue
            keys = {(u["item_id"], int(u["seed"])) for u in base}
            rows = [r for r in rows_all if (r["item_id"], int(r.get("seed", 0))) in keys]
            target = float(np.mean([u["cost_usd"] for u in base]))
            mu, cost = matched_price(rows, target)
            entry = {"baseline_cost": target, "n": len(rows), "baseline": summary(base, samples),
                     "mu*_cost": mean_cost_at(rows, mu_star)}
            if mu is None:
                entry.update({"feasible": False, "stage0_cost": cost})
            else:
                mm = mm_units_at(rows, mu)
                entry.update({"feasible": True, "mu": mu, "mathmage_cost": cost, "mathmage": summary(mm, samples),
                              "mathmage - baseline": contrast(mm, base, samples)})
            res[name] = entry
        out[key] = res
        V6R._BOOT_CACHE.clear()
    return out


def write_e(e):
    lines = ["## E. MathMage at the baseline's cost", "",
             "For each baseline, MathMage's replayed price (maximal-run anytime prefixes, frontier.stop_index) whose mean "
             "cost per unit is closest to the baseline's without exceeding it, on the baseline's units. The price is "
             "chosen by test-set cost only (blind to correctness). Paired macro difference in points (unadjusted).", ""]
    rows = []
    for key, res in e.items():
        for name, r in res.items():
            if name == "mu_star":
                continue
            if not r["feasible"]:
                rows.append([key, name, r["n"], fa(r["baseline"]), f"{1000 * r['baseline_cost']:.2f}", "--",
                             f"stage 0 alone costs {1000 * r['stage0_cost']:.2f}", "--", "--"])
                continue
            c = r["mathmage - baseline"]
            rows.append([key, name, r["n"], fa(r["baseline"]), f"{1000 * r['baseline_cost']:.2f}", f"{r['mu']:.4g}",
                         f"{1000 * r['mathmage_cost']:.2f}", fa(r["mathmage"]), fc(c) + f", p {fp(c['p'])}"])
    lines += table(["Set", "Baseline", "Units", "Baseline acc", "$/1k", "Matched mu", "MathMage $/1k",
                    "MathMage acc", "MathMage - baseline"], rows)
    return lines


# ----------------------------------------------------------------------------- F. numbers to reconcile
def ledger_split():
    """C1. The committed ledger total, split at the wave boundaries recorded in the plans."""
    logs = REPO / "logs"
    live_total, raw = 0.0, {}
    for path in sorted(logs.glob("ledger_archive_*.jsonl")) + [logs / "ledger.jsonl"]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event", "commit") != "commit":
                continue
            if path.name == "ledger.jsonl":
                live_total += float(row["cost_usd"])          # what build_v6_numbers sums (compacted + raw rows)
            if "compacted" not in row:
                raw.setdefault(row["token"], row)              # archives overlap slightly; a token commits once
    rows = sorted(raw.values(), key=lambda r: r["ts"])
    raw_total = sum(float(r["cost_usd"]) for r in rows)
    plans = {name: json.loads((RUNS / path).read_text(encoding="utf-8")) for name, path in
             (("v5", "program_v5/plan.json"), ("v6 stage 1", "program_v6/plan.json"),
              ("v6 stage 2", "program_v6/plan_sat26.json"), ("v7 parity", "program_v7/plan_v7.json"))}
    last_v5 = max(r["ts"] for r in rows if str(r.get("experiment", "")).startswith("v5_"))
    marks = [("end of wave 3 (last v5 commit)", last_v5, True), ("v6 stage-1 freeze", plans["v6 stage 1"]["created_at_utc"], False),
             ("v6 stage-2 freeze", plans["v6 stage 2"]["created_at_utc"], False),
             ("v7 parity freeze", plans["v7 parity"]["created_at_utc"], False)]
    cum = {}
    for label, ts, inclusive in marks:
        cum[label] = {"ts": ts, "cum_usd": sum(float(r["cost_usd"]) for r in rows if (r["ts"] <= ts if inclusive else r["ts"] < ts)),
                      "plan_spent_before_usd": next((p["budget"].get("spent_before_usd") for n, p in plans.items()
                                                     if p["created_at_utc"] == ts), None)}

    def between(start, end):
        out = defaultdict(float)
        for r in rows:
            if start < r["ts"] <= end if start else r["ts"] <= end:
                out[r["experiment"]] += float(r["cost_usd"])
        return dict(out)
    s1, par = plans["v6 stage 1"]["created_at_utc"], plans["v7 parity"]["created_at_utc"]
    parts = {"waves 1-3": between(None, last_v5), "after wave 3, before the stage-1 freeze": between(last_v5, s1),
             "wave 4 after the stage-1 freeze": between(s1, par), "parity follow-up": between(par, "9999")}
    # the strict/inclusive boundary at s1/par matters only if a commit carries the exact freeze timestamp (none does)
    return {"live_ledger_total": live_total, "reconstructed_raw_total": raw_total, "raw_commits": len(rows),
            "marks": cum, "parts": {k: {"total": sum(v.values()), "by_experiment": v} for k, v in parts.items()},
            "paper_formula_wave4": live_total - sum(parts["parity follow-up"].values()) - 67.45}


def e1_posterior_mismatch(sets, registry):
    """C2. Table 23 uses the logged stage-0 pick (anytime[0]); Table 24 re-scores the reconstructed pick."""
    rows = sets["E1"]["rows"]
    artifact = json.loads(Path(ARTIFACT["sat"]).read_text(encoding="utf-8"))
    stage0, _, mismatches = R.stage0_analysis(rows, artifact["posterior_params"], registry)
    out = {"mismatch_counts": dict(mismatches), "units": []}
    for row, rec in zip(rows, stage0["posterior (full)"]):
        logged = bool(row["anytime"][0]["correct"])
        if bool(rec["final_correct"]) != logged:
            cands = [{"id": c["id"], "answer": c.get("answer"), "valid": c.get("valid", True),
                      "graded_correct": bool(row["candidate_grades"].get(c["id"], {}).get("correct"))}
                     for c in row["_candidates"] if c["id"].startswith("s0-")]
            out["units"].append({"item_id": row["item_id"], "benchmark": row["benchmark"], "logged_correct": logged,
                                 "reconstructed_correct": bool(rec["final_correct"]),
                                 "logged_best_candidate": (row.get("_steps") or [{}])[0].get("best_candidate"),
                                 "logged_best_answer": (row.get("_steps") or [{}])[0].get("best_answer"),
                                 "gold": registry_answer(row["item_id"]), "stage0_candidates": cands})
    by = lambda units: V4R.macro_accuracy(units)  # noqa: E731
    out["macro_logged"] = by(sets["E1"]["methods"]["posterior"])
    out["macro_reconstructed"] = by(stage0["posterior (full)"])
    out["macro_weighted_vote"] = by(sets["E1"]["methods"]["weighted vote + program"])
    return out


def registry_answer(item_id):
    from mathmage.grading.vault import load_vault
    vault = load_vault()                                  # the base registry's sealed answers (E1's items live there)
    return vault[item_id].answer if item_id in vault else None


def scale_pools(sets, registry):
    """C3/C4. Pool sizes of the five-fold calibration-scale study (analysis/v6_learning.py), per fold."""
    from mathmage.experiments.artifacts import digest
    out = {}
    for roster, keys in (("sat", ("E1", "sat216")), ("open", ("E2", "open1968"))):
        summary_json = json.loads((OUT_T / f"v6_learning_{roster}.json").read_text(encoding="utf-8"))
        items = sorted({r["item_id"] for k in keys for r in sets[k]["rows"]})
        dropped = set(summary_json["dropped_items"])
        pool = [i for i in items if i not in dropped]
        family = {i: registry[i].family_id for i in pool}
        fold = {f: int(digest(["s10-fold", f])[:8], 16) % 5 for f in sorted(set(family.values()))}
        per_fold = []
        for f in range(5):
            held = [i for i in pool if fold[family[i]] == f]
            per_fold.append({"fold": f, "held_out_problems": len(held), "calibration_pool_all": 16 + len(pool) - len(held)})
        out[roster] = {"distinct_recorded_problems": len(items), "dropped": len(dropped), "pool_items": len(pool),
                       "pool_items_json": summary_json["pool_items"], "paper_all_point": 16 + len(pool),
                       "per_fold": per_fold,
                       "max_all_point": max(p["calibration_pool_all"] for p in per_fold),
                       "min_all_point": min(p["calibration_pool_all"] for p in per_fold)}
    return out


def exact_sc(labels, right, k):
    """Exact SC@k over every k-subset of the pooled samples (ties broken uniformly), as V4R.pooled_sc's vote()."""
    labels = np.asarray(labels)
    n = len(labels)
    if k > n:
        return None
    combos = np.array(list(itertools.combinations(range(n), k)))
    L = labels[combos]
    nl = int(labels.max()) + 1
    if nl <= 0:
        return 0.0
    counts = np.zeros((len(combos), nl))
    for j in range(k):
        col = L[:, j]
        ok = col >= 0
        np.add.at(counts, (np.nonzero(ok)[0], col[ok]), 1)
    best = counts.max(1)
    tops = (counts == best[:, None]) & (best[:, None] > 0)
    rmask = np.zeros(nl, bool)
    rmask[[r for r in right if r >= 0]] = True
    val = np.where(best > 0, (tops & rmask).sum(1) / np.maximum(tops.sum(1), 1), 0.0)
    return float(val.mean())


def sc5_exact(sets, registry):
    """C5. Pooled-seed SC@5 is a 300-subset Monte Carlo estimate per item; its exact value and the two table values."""
    out = {}
    for key, method in (("E2", "SC@5 (pooled seeds, AIME only)"), ("open1968", "SC"), ("fresh_open", "SC@5 (pooled seeds)")):
        rows = sets[key]["rows"]
        by_item = defaultdict(list)
        for r in rows:
            by_item[r["item_id"]].append(r)
        exact = {}
        for item_id, item_rows in by_item.items():
            pool = [(c.get("answer"), bool(r["candidate_grades"].get(c["id"], {}).get("correct")))
                    for r in item_rows for c in r["_candidates"] if c["id"] in MEMBER_IDS]
            if len(pool) < 5:
                continue
            index = [i for i, (a, _) in enumerate(pool) if a]
            labs = dict(zip(index, cluster([pool[i][0] for i in index], registry[item_id].answer_format))) if index else {}
            labels = [labs.get(i, -1) for i in range(len(pool))]
            right = {labs[i] for i in index if pool[i][1]}
            exact[item_id] = exact_sc(labels, right, 5)
        units = sets[key]["methods"][method]
        mc = defaultdict(list)
        for u in units:
            mc[u["item_id"]].append(u["final_correct"])
        bench = {}
        for u in units:
            bench.setdefault(u["benchmark"], set()).add(u["item_id"])
        per_bench = {b: {"table_mc": float(np.mean([np.mean(mc[i]) for i in ids])),
                         "exact": float(np.mean([exact[i] for i in ids]))} for b, ids in sorted(bench.items())}
        out[key] = {"method": method, "per_benchmark": per_bench,
                    "macro_table_mc": float(np.mean([v["table_mc"] for v in per_bench.values()])),
                    "macro_exact": float(np.mean([v["exact"] for v in per_bench.values()]))}
    return out


def cost_decomposition(sets):
    """C7. Mean cost per unit ($ per 1k units) of each stage, and what priced scaffolds add over stage 0."""
    out = {}
    for key in SETS:
        m = sets[key]["methods"]
        mean = lambda name: float(np.mean([u["cost_usd"] for u in m[name]])) if m.get(name) else None  # noqa: E731
        rows = sets[key]["rows"]
        checks = float(np.mean([R.call_cost(r, "verify_partial") for r in rows]))
        out[key] = {"members (vote)": mean("vote"), "members + program": mean("vote + program"),
                    "certificate checks": checks, "stage-0 posterior": mean("posterior"), "mu*": mean("mu*"),
                    "maximal": mean("maximal")}
        out[key]["scaffolds at mu* (mu* - posterior)"] = out[key]["mu*"] - out[key]["stage-0 posterior"]
        out[key]["scaffolds, maximal"] = out[key]["maximal"] - out[key]["stage-0 posterior"]
    return out


def agreement_2026(sets, registry):
    """C8. The 2026 team's 'all three differ' class (v6_agreement.pattern_stats), with counts."""
    rows = sets["fresh26"]["rows"]
    out = defaultdict(lambda: {"units": 0, "gpt_right": 0, "program_answered": 0, "program_right": 0,
                               "posterior_right": 0, "mu_right": 0})
    mu = {(u["item_id"], u["seed"]): u["final_correct"] for u in sets["fresh26"]["methods"]["mu*"]}
    post = {(u["item_id"], u["seed"]): u["final_correct"] for u in sets["fresh26"]["methods"]["posterior"]}
    for row in rows:
        cands = [c for c in row["_candidates"] if c["id"].startswith("s0-")]
        grades = row["candidate_grades"]
        members = sorted((c for c in cands if c["phase"] not in TOOL), key=lambda c: c["id"])
        program = [c for c in cands if c["phase"] in TOOL]
        answered = [c for c in members if c.get("valid", True) and c.get("answer") is not None]
        labels = dict(zip([c["id"] for c in answered], cluster([c["answer"] for c in answered],
                                                               registry[row["item_id"]].answer_format))) if answered else {}
        keys = [labels.get(c["id"], f"abstain:{c['id']}") for c in members]
        kind = {1: "unanimous", 2: "2-1 split"}.get(len(set(keys)), "all differ")
        s = out[kind]
        s["units"] += 1
        s["gpt_right"] += sum(bool(grades.get(c["id"], {}).get("correct")) for c in members
                              if c.get("model_key") == "gpt-5-mini-low")
        for c in program:
            if c.get("valid", True) and c.get("answer") is not None:
                s["program_answered"] += 1
                s["program_right"] += bool(grades.get(c["id"], {}).get("correct"))
        key = (row["item_id"], row.get("seed", 0))
        s["posterior_right"] += bool(post.get(key))
        s["mu_right"] += bool(mu.get(key))
    return {k: dict(v) for k, v in out.items()}


TABLE1 = {"E1": ["best member", "vote", "SC", "USC", "debate", "MoA", "mu*", "maximal"],
          "sat216": ["best member", "vote", "SC", "USC", "debate", "MoA", "mu*", "maximal"],
          "fresh26": ["best member", "vote", "SC@10 (DeepSeek-V3)", "USC", "debate", "MoA", "mu*", "maximal"],
          "E2": ["best member", "vote", "USC", "debate", "MoA", "mu*", "maximal"],
          "open1968": ["best member", "vote", "SC", "USC", "debate", "MoA", "mu*", "maximal"],
          "fresh_open": ["best member", "vote", "SC@5 (pooled seeds)", "USC", "debate", "MoA", "mu*", "maximal"]}
MEMBERS = ("o3-mini (low)", "Claude Haiku 4.5", "DeepSeek-V3", "GPT-5-mini (low)", "single sample (mean of 3)")


def bolding(sets, rules):
    """C9. Most accurate method among Table 1's rows and among every reported method (oracles excluded)."""
    out = {}
    for key in SETS:
        m = {**sets[key]["methods"], **rules[key]}
        macro = {n: V4R.macro_accuracy(u) for n, u in m.items() if u and "oracle" not in n and n != "single sample"}
        members = {n: v for n, v in macro.items() if n in MEMBERS and n != "single sample (mean of 3)"} or \
            {n: v for n, v in macro.items() if n == "single sample (mean of 3)"}
        best_member = max(members, key=members.get)
        shown = {("best member" if n == "best member" else n): (macro[best_member] if n == "best member" else macro.get(n))
                 for n in TABLE1[key]}
        shown = {n: v for n, v in shown.items() if v is not None}
        top_shown = max(shown, key=shown.get)
        top_all = max(macro, key=macro.get)
        above = sorted(((n, v) for n, v in macro.items() if v > shown[top_shown] + 1e-12), key=lambda x: -x[1])
        out[key] = {"table1_top": (top_shown, shown[top_shown]), "overall_top": (top_all, macro[top_all]),
                    "methods_above_table1_top": above, "best_member": (best_member, macro[best_member])}
    return out


def program_reliability(sets):
    """The program's accuracy counting abstentions as wrong (Tables 14-15) and conditional on answering (Table 25)."""
    out = {}
    for key in SETS:
        rows, m = sets[key]["rows"], sets[key]["methods"]
        answered, right = defaultdict(list), defaultdict(list)
        for r in rows:
            tool = next((c for c in r["_candidates"] if c["id"] == "s0-tool"), None)
            ok_answer = bool(tool and tool.get("valid", True) and tool.get("answer") is not None)
            answered[r["benchmark"]].append(ok_answer)
            right[r["benchmark"]].append(bool(r["candidate_grades"].get("s0-tool", {}).get("correct")))
        n_ans = sum(sum(v) for v in answered.values())
        n_right = sum(sum(v) for v in right.values())
        cond_macro = float(np.mean([sum(right[b]) / max(1, sum(answered[b])) for b in answered]))
        members = {n: V4R.macro_accuracy(m[n]) for n in MEMBERS if m.get(n)}
        prog = V4R.macro_accuracy(m["program"])
        out[key] = {"program_macro_counting_abstentions": prog, "answer_rate": n_ans / len(rows),
                    "conditional_micro": n_right / max(1, n_ans), "conditional_macro": cond_macro,
                    "members_macro": members, "program_lowest_counting_abstentions": prog < min(members.values()),
                    "program_highest_conditional": cond_macro > max(members.values())}
    return out


def section_f(sets, rules, registry):
    return {"C1 ledger": ledger_split(), "C2 E1 posterior": e1_posterior_mismatch(sets, registry),
            "C3/C4 scale pools": scale_pools(sets, registry), "C5 SC@5 exact": sc5_exact(sets, registry),
            "C7 cost": cost_decomposition(sets), "C8 2026 agreement": agreement_2026(sets, registry),
            "C9 bolding": bolding(sets, rules), "program reliability": program_reliability(sets)}


def write_f(f):
    lines = ["## F. Numbers to reconcile", ""]
    led = f["C1 ledger"]
    lines += [f"**C1 ledger.** Committed total ${led['live_ledger_total']:.4f} (live ledger); raw commits rebuilt from the "
              f"archives: {led['raw_commits']} commits, ${led['reconstructed_raw_total']:.4f}. The paper's wave-4 macro "
              f"is total - parity - 67.45 = ${led['paper_formula_wave4']:.4f}.", ""]
    lines += table(["Part", "USD", "By experiment"],
                   [[k, f"{v['total']:.4f}", "; ".join(f"{e} {c:.4f}" for e, c in sorted(v["by_experiment"].items()))]
                    for k, v in led["parts"].items()])
    lines += table(["Mark", "UTC", "Ledger at mark", "Plan's recorded spend before"],
                   [[k, v["ts"][:19], f"{v['cum_usd']:.4f}", "--" if v["plan_spent_before_usd"] is None else
                     f"{v['plan_spent_before_usd']:.4f}"] for k, v in led["marks"].items()])
    c2 = f["C2 E1 posterior"]
    lines += [f"**C2 E1 stage-0 posterior.** Logged (Tables 14/23) {100 * c2['macro_logged']:.2f}; reconstructed "
              f"(Table 24) {100 * c2['macro_reconstructed']:.2f}; weighted vote + program {100 * c2['macro_weighted_vote']:.2f}. "
              f"Reproduction mismatches: {c2['mismatch_counts']}.", ""]
    for u in c2["units"]:
        lines.append(f"- {u['item_id']}: logged correct {u['logged_correct']}, reconstructed {u['reconstructed_correct']}; "
                     f"logged pick {u['logged_best_candidate']} = {u['logged_best_answer']!r}; gold {u['gold']!r}; stage 0: "
                     + "; ".join(f"{c['id']} {c['answer']!r} ({'right' if c['graded_correct'] else 'wrong'})"
                                 for c in u["stage0_candidates"]))
    lines.append("")
    sp = f["C3/C4 scale pools"]
    lines += ["**C3/C4 calibration-scale pools** ('all' point = 16 training problems + every pool problem outside the "
              "held-out fold):", ""]
    lines += table(["Team", "Distinct recorded problems", "Dropped", "Pool", "16 + pool (paper)", "Per-fold 'all' point",
                    "Held-out problems per fold"],
                   [[k, v["distinct_recorded_problems"], v["dropped"], f"{v['pool_items']} (json {v['pool_items_json']})",
                     v["paper_all_point"], ", ".join(str(p["calibration_pool_all"]) for p in v["per_fold"]),
                     ", ".join(str(p["held_out_problems"]) for p in v["per_fold"])] for k, v in sp.items()])
    sc = f["C5 SC@5 exact"]
    lines += ["**C5 pooled-seed SC@5** (table values are 300-subset Monte Carlo estimates per item; exact = every "
              "5-subset of the item's 24 pooled stage-0 samples):", ""]
    lines += table(["Set", "Benchmark", "Table (MC)", "Exact"],
                   [[k, b, f"{100 * v['table_mc']:.2f}", f"{100 * v['exact']:.2f}"] for k, s in sc.items()
                    for b, v in s["per_benchmark"].items()] +
                   [[k, "macro", f"{100 * s['macro_table_mc']:.2f}", f"{100 * s['macro_exact']:.2f}"] for k, s in sc.items()])
    cd = f["C7 cost"]
    lines += ["**C7 cost per 1k units (USD).**", ""]
    cols = ["members (vote)", "members + program", "certificate checks", "stage-0 posterior", "mu*", "maximal",
            "scaffolds at mu* (mu* - posterior)", "scaffolds, maximal"]
    lines += table(["Set"] + cols, [[k] + [f"{1000 * v[c]:.3f}" for c in cols] for k, v in cd.items()])
    ag = f["C8 2026 agreement"]
    lines += ["**C8 2026 team, members' stage-0 agreement** (v6_agreement's classes):", ""]
    lines += table(["Class", "Units", "GPT-5-mini right", "Program answered", "Program right", "Posterior right", "mu* right"],
                   [[k, v["units"], f"{v['gpt_right']} ({100 * v['gpt_right'] / v['units']:.1f}%)", v["program_answered"],
                     f"{v['program_right']} ({100 * v['program_right'] / max(1, v['program_answered']):.1f}% of answered; "
                     f"{100 * v['program_right'] / v['units']:.1f}% of units)",
                     f"{v['posterior_right']} ({100 * v['posterior_right'] / v['units']:.1f}%)",
                     f"{v['mu_right']} ({100 * v['mu_right'] / v['units']:.1f}%)"] for k, v in ag.items()])
    bo = f["C9 bolding"]
    lines += ["**C9 bolding.**", ""]
    lines += table(["Set", "Table 1 top", "Overall top", "Methods above Table 1's top"],
                   [[k, f"{v['table1_top'][0]} {100 * v['table1_top'][1]:.1f}", f"{v['overall_top'][0]} {100 * v['overall_top'][1]:.1f}",
                     "; ".join(f"{n} {100 * x:.1f}" for n, x in v["methods_above_table1_top"]) or "none"] for k, v in bo.items()])
    pr = f["program reliability"]
    lines += ["**Program reliability** (macro accuracy counting an abstention as wrong; conditional = on answered units):", ""]
    lines += table(["Set", "Program (abstain = wrong)", "Answer rate", "Conditional (micro / macro)", "Members (macro)",
                    "Program lowest?", "Program highest conditional?"],
                   [[k, f"{100 * v['program_macro_counting_abstentions']:.1f}", f"{100 * v['answer_rate']:.1f}",
                     f"{100 * v['conditional_micro']:.1f} / {100 * v['conditional_macro']:.1f}",
                     "; ".join(f"{n} {100 * x:.1f}" for n, x in v["members_macro"].items()),
                     "yes" if v["program_lowest_counting_abstentions"] else "no",
                     "yes" if v["program_highest_conditional"] else "no"] for k, v in pr.items()])
    return lines


def write_a(a):
    lines = ["## A. W2: does the lead fade on the newest problems?", "",
             "Macro accuracy (%), 95% clustered bootstrap intervals. 'mu* -' is MathMage at the frozen price minus the "
             "row's method (paired, unadjusted p). 'Recorded Holm' is the prespecified family's adjusted p where the "
             "contrast belonged to one (v4 H3 for the 93; v5 H6 for the 123; v4 H1/v5 H8 on all of E1).", ""]
    for parent, (new, old) in (("sat216", ("strict93", "april123")), ("E1", ("E1_post63", "E1_rest174"))):
        bn, bo = a["blocks"][new], a["blocks"][old]
        inter = a["interactions"][parent]["contrasts"]
        lines.append(f"### {SET_LABEL[parent]}: {bn['label']} vs {bo['label']}")
        lines.append("")
        rows = []
        order = [m for m in bn["methods"] if m in bo["methods"]]
        for m in order:
            cn, co = bn["mu_star_minus"].get(m), bo["mu_star_minus"].get(m)
            rec = lambda c: "" if not c or not c.get("recorded_holm") else f" (Holm {fp(c['recorded_holm']['holm_p'])})"  # noqa: E731
            ic = inter.get(m)
            rows.append([m, fa(bn["methods"][m]), fa(bo["methods"][m]),
                         (fc(cn) + f", p {fp(cn['p'])}" + rec(cn)) if cn else "",
                         (fc(co) + f", p {fp(co['p'])}" + rec(co)) if co else "",
                         (fc(ic) + f", p {fp(ic['p'])}") if ic else ""])
        lines += table(["Method", f"Acc. newer (n={bn['n_units']})", f"Acc. older (n={bo['n_units']})",
                        "mu* - method, newer", "mu* - method, older", "Interaction (newer - older lead)"], rows)
        cols = ["mu*", "posterior", "vote", "SC", "USC", "debate", "MoA", "program first", "oracle (stage 0)"]
        rows = []
        for blk in (bn, bo):
            benches = sorted(blk["methods"]["mu*"]["by_benchmark"])
            for b in benches:
                cells = [blk["methods"][c]["by_benchmark"].get(b) if c in blk["methods"] else None for c in cols]
                rows.append([b, blk["label"].split(" (")[0]] + ["--" if v is None else f"{100 * v:.1f}" for v in cells])
        lines += [f"Per contest ({SET_LABEL[parent]}; accuracy %):", ""]
        lines += table(["Contest", "Subset"] + cols, rows)
    lines += ["Exposure check on the 216 (difference-in-differences of author accuracy, 93 newer minus 123 April-2025; "
              "Haiku 4.5's cutoff falls between them, the others' before both; exposure would make Haiku's margin "
              "shrink on the 93, i.e. a negative value in its rows):", ""]
    lines += table(["Authors", "(A - B) on 93 minus (A - B) on 123", "p"],
                   [[k, fc(v), fp(v["p"])] for k, v in a["exposure_check"].items()])
    return lines


WRITERS = {"A": write_a, "B": write_b, "C": write_c, "D": write_d, "E": write_e, "F": write_f}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", help="pickle of the loaded units (built on first use)")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--sections", default="A,B,C,D,E,F")
    args = parser.parse_args()
    started = time.time()
    sets = load(args.cache)
    for key in SETS:
        s = sets[key]
        print(key, s["team"], len(s["rows"]), {m: len(u) for m, u in s["methods"].items()}, flush=True)
    if args.build_only:
        return
    registry = V6R.Registry6()
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    path = OUT_T / "v8_noncall.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.exists() and set(sections) != set(WRITERS) else {}
    rules, sensitivity, checks, weights, thetas = rule_units(sets, registry)
    print(f"rules ready ({time.time() - started:.0f} s)", flush=True)
    for name in sections:
        t0 = time.time()
        if name == "A":
            result["A"] = section_a(sets, rules, args.samples)
        elif name == "B":
            result["B"] = section_b(min(args.samples, 2000))
        elif name == "C":
            result["C"] = section_c(sets, rules, sensitivity, checks, weights, thetas, args.samples)
        elif name == "D":
            result["D"] = section_d(sets, registry, args.samples)
        elif name == "E":
            result["E"] = section_e(sets, args.samples)
        elif name == "F":
            result["F"] = section_f(sets, rules, registry)
        V6R._BOOT_CACHE.clear()
        print(f"section {name} done ({time.time() - t0:.0f} s)", flush=True)
        result["_meta"] = {"samples": args.samples, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "script": "analysis/v8_noncall.py", "api_calls": 0}
        path.write_text(json.dumps(V6R.to_jsonable(result), indent=1), encoding="utf-8")
        save_memo(args.cache)
    result = json.loads(path.read_text(encoding="utf-8"))
    lines = ["# Review follow-up: analyses without new calls (analysis/v8_noncall.py)", "",
             f"Recomputed from the recorded runs; {result['_meta']['samples']} bootstrap draws (seed 0); no API calls. "
             "Sets: " + "; ".join(f"{k} = {v}" for k, v in SET_LABEL.items()) + ".", ""]
    for name in WRITERS:
        if name in result:
            lines += WRITERS[name](result[name])
    (OUT_T / "v8_noncall.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path} and v8_noncall.md ({time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        V6R.GUARD.CHILD.shutdown()
        V6R.GUARD.PARSE_CHILD.shutdown()
