"""Write the v8 numbers and generated tables into the paper (no API calls).

    python analysis/v8_macros.py <path to main.tex> [<path to main_preprint.tex> ...]

Reads results/tables/{v8_results,v8_md_sets,v8_decompose,v8_noncall,v8_w3_pricing}.json and replaces, in each file:
  - the macro block between "% ---- v8 numbers (BEGIN ...)" and "% ---- v8 numbers (END)";
  - the body of every generated table between "%% BEGIN v8:<name>" and "%% END v8:<name>".
A number the analysis does not have yet prints as a bold ?? so a draft can never silently carry a stale value.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
T = REPO / "results/tables"
MISSING = r"\textbf{??}"


def load(name):
    path = T / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


R, MDS, DEC, NC, W3, POOL, HOL = (load(n) for n in ("v8_results.json", "v8_md_sets.json", "v8_decompose.json",
                                                     "v8_noncall.json", "v8_w3_pricing.json", "v8_pooled.json",
                                                     "v8_holistic.json"))


# ----------------------------------------------------------------------------- formatting
def sgn(x, d=1):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.{d}f}"


def pts(c, d=1):
    return sgn(100 * c["estimate"], d) if c and "estimate" in c else MISSING


def ci(c, d=1):
    return f"[{sgn(100 * c['low'], d)}, {sgn(100 * c['high'], d)}]" if c and "low" in c else MISSING


def pval(p):
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def holm(c):
    if not c or "holm_p" not in c:
        return MISSING
    return "Holm " + pval(c["holm_p"])


def acc(s, d=1):
    return f"{100 * s['macro']:.{d}f}" if s else MISSING


def passes(c, alpha=0.05):
    return bool(c) and "estimate" in c and c.get("holm_p", c.get("p", 1.0)) < alpha and c["estimate"] > 0


def sig_ci(c):
    """95% interval excludes zero in MathMage's favour (+1), against it (-1), or neither (0)."""
    if not c or "low" not in c:
        return 0
    return 1 if c["low"] > 0 else -1 if c["high"] < 0 else 0


# ----------------------------------------------------------------------------- the six earlier sets (tab:sets)
SIX = (("E1", "sat"), ("sat216", "sat"), ("fresh26", "sat26"), ("E2", "open"), ("open1968", "open"),
       ("fresh_open", "lane"))
SC_NAME = {"E1": "SC", "sat216": "SC", "fresh26": "SC@5 (GPT-5-mini)", "E2": None, "open1968": "SC",
           "fresh_open": "SC@5 (pooled seeds)"}
ROWS6 = (("Majority vote", "vote", "ref"), ("Self-consistency", "SC", ""),
         ("Program first", "program first", ""), ("Weighted vote + program", "weighted vote + program", ""),
         ("USC + program", "USC + program", ""), ("MoA + program", "MoA + program", ""),
         ("Debate + program", "debate + program", ""), (r"\mm without revision ($\mus$)", "mu*", ""),
         (r"\mm", "MathMage-D", "mm"))


def six_method(key, name):
    b = (MDS.get("sets") or {}).get(key)
    if not b:
        return None, None
    if name == "SC":
        name = SC_NAME[key]
        if name is None:
            return None, None
    s = b["methods"].get(name)
    c = b["contrasts"].get(f"MathMage-D vs {name}")
    return s, c


def table_sets():
    lines = []
    best = {}
    for key, _ in SIX:
        vals = [six_method(key, n)[0] for _, n, _ in ROWS6]
        best[key] = max((s["macro"] for s in vals if s), default=None)
    for label, name, shade in ROWS6:
        cells = []
        for key, _ in SIX:
            s, c = six_method(key, name)
            if not s:
                cells.append(r"\mv{--}\nosd")
                continue
            v = f"{100 * s['macro']:.1f}"
            if best[key] is not None and abs(s["macro"] - best[key]) < 5e-4:
                v = rf"\textbf{{{v}}}"
            se = f"{100 * s['sd']:.1f}"
            mark = sig_ci(c) if name != "MathMage-D" else 0
            sd = rf"\pmsds{{{se}}}" if mark > 0 else rf"\pmsdr{{{se}}}" if mark < 0 else rf"\pmsd{{{se}}}"
            cells.append(rf"\mv{{{v}}}{sd}")
        prefix = {"ref": r"\shadeRef ", "mm": r"\shadeMM ", "": ""}[shade]
        lines.append(f"    {prefix}{label} & " + " & ".join(cells) + r" \\")
        if name in ("SC", "weighted vote + program", "debate + program"):
            lines.append(r"    \addlinespace[1pt]")
    cost = []
    for key, _ in SIX:
        s, _ = six_method(key, "MathMage-D")
        d, _ = six_method(key, "debate + program")
        cost.append(rf"\mv{{{s['cost'] / d['cost']:.2f}}}\nosd" if s and d else r"\mv{--}\nosd")
    lines.append(r"    \midrule")
    lines.append(r"    \mm's cost ($\times$ debate) & " + " & ".join(cost) + r" \\")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- the fifth wave (tab:wave5)
def wave5_block():
    # Blinding: no fifth-wave number enters the paper before batch c's plan is frozen (AMENDMENTS #10, #11).
    if not (REPO / "runs/live_20261018/program_v8/plan_v8c.json").exists():
        return None
    return R.get("wave5") or R.get("wave5_bc") or R.get("wave5_b")


ROWS5 = (("Majority vote", "vote", "ref"), ("Strongest SC@5", "SC", ""),
         ("Weighted vote + prog.", "weighted vote + program", ""),
         ("USC + program", "USC + program", ""), ("MoA + program", "MoA + program", ""),
         ("Debate + program", "debate + program", ""), ("Adaptive debate + prog.", "adaptive debate + program", ""),
         (r"\mm", "MathMage-D", "mm"), (r"\quad without revision", "mu*", ""))


def five_method(team, name):
    w = wave5_block()
    b = (w or {}).get("teams", {}).get(team)
    if not b:
        return None, None, None
    if name == "SC":
        name = "SC@5 (GPT-5-mini)" if team == "sat26" else "SC@5 (pooled seeds)"
    s = b["methods"].get(name)
    c = b["primary"].get(f"MathMage-D vs {name}") or b["secondary"].get(f"MathMage-D vs {name}")
    return s, c, b


def table_wave5():
    lines = []
    best = {}
    for team in ("sat26", "lane"):
        vals = [five_method(team, n)[0] for _, n, _ in ROWS5]
        best[team] = max((s["macro"] for s in vals if s), default=None)
    for label, name, shade in ROWS5:
        cells = []
        for team in ("sat26", "lane"):
            s, c, b = five_method(team, name)
            if not s:
                cells += [r"\mv{--}\nosd", "--"]
                continue
            v = f"{100 * s['macro']:.1f}"
            if best[team] is not None and abs(s["macro"] - best[team]) < 5e-4:
                v = rf"\textbf{{{v}}}"
            se = f"{100 * s['sd']:.1f}" if "sd" in s else "--"
            star = bool(c) and "holm_p" in c and c["holm_p"] < 0.05 and c["estimate"] > 0
            sd = rf"\pmsds{{{se}}}" if star else rf"\pmsd{{{se}}}"
            cost = 1000 * s["cost"]
            cells += [rf"\mv{{{v}}}{sd}", f"{cost:.1f}" if team == "sat26" else f"{cost:.2f}"]
        prefix = {"ref": r"\shadeRef ", "mm": r"\shadeMM ", "": ""}[shade]
        lines.append(f"    {prefix}{label} & " + " & ".join(cells) + r" \\")
        if name in ("weighted vote + program", "debate + program", "adaptive debate + program"):
            lines.append(r"    \midrule" if name == "adaptive debate + program" else r"    \addlinespace[1pt]")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- the same revisions (tab:same-revisions)
def table_same_revisions():
    rep = (DEC.get("report") or {})
    lines = []
    order = [("heldout:E1", "E$_1$"), ("heldout:sat216", "SAT-style MA"), ("heldout:E2", "E$_2$"),
             ("heldout:open1968", "Open-weight MA"), ("wave5:sat26", "2026, fifth wave"),
             ("wave5:lane", "Open-weight, fifth wave"), ("pooled (held-out + fifth wave)", r"\textbf{Pooled}"),
             ("dev:sat26", r"2026, fourth wave$^\dagger$"), ("dev:lane", r"Open-weight, fourth wave$^\dagger$")]
    for key, label in order:
        b = rep.get(key)
        if not b:
            continue
        m = b["methods"]
        e = b["contrasts"].get("weigh, echo vs count")
        i = b["contrasts"].get("weigh, echo vs weigh, indep.")
        row = [label, acc(m.get("count")), acc(m.get("weigh, indep.")), acc(m.get("weigh, echo")),
               f"{pts(e)} {ci(e)}", f"{pts(i)}"]
        lines.append("    " + " & ".join(row) + r" \\")
        if key.startswith("pooled"):
            lines.append(r"    \midrule")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- macros
WORD = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def macros():
    m = {}
    w = wave5_block()
    if w:
        m["vFiveN"] = str(max(b["n_problems"] for b in w["teams"].values()))
        for team, key in (("sat26", "Sat"), ("lane", "Open")):
            b = w["teams"].get(team)
            if not b:
                continue
            meth, prim, sec = b["methods"], b["primary"], b["secondary"]
            md = meth.get("MathMage-D")
            m[f"vFive{key}MD"] = acc(md)
            m[f"vFive{key}DebPAcc"] = acc(meth.get("debate + program"))
            npass = sum(passes(c) for c in prim.values())
            m[f"vFive{key}Passed"] = WORD[npass]          # prose: "three of five"
            m[f"_n{key}Passed"] = str(npass)
            deb = prim.get("MathMage-D vs debate + program")
            m[f"vFive{key}LeadDebP"] = pts(deb)
            m[f"vFive{key}LeadDebPCI"] = ci(deb)
            m[f"vFive{key}HolmDebP"] = holm(deb)
            lead = [c["estimate"] for c in prim.values() if c]
            m[f"vFive{key}LeadMin"] = sgn(100 * min(lead)) if lead else MISSING
            m[f"vFive{key}LeadMax"] = sgn(100 * max(lead)) if lead else MISSING
            dp, ad = meth.get("debate + program"), meth.get("adaptive debate + program")
            if md and dp:
                m[f"vFive{key}ShareDebP"] = f"{100 * md['cost'] / dp['cost']:.0f}"
            if md and ad:
                m[f"vFive{key}ShareAdaDebP"] = f"{100 * md['cost'] / ad['cost']:.0f}"
            m[f"vFive{key}LeadMMSixteen"] = pts(sec.get("MathMage-D vs mu*"))
            m[f"vFive{key}LeadMMSixteenCI"] = ci(sec.get("MathMage-D vs mu*"))
            m[f"vFive{key}RevisionGain"] = pts(sec.get("MathMage-D vs MathMage-16 at mu_D"))
            m[f"vFive{key}LeadAdaDebP"] = pts(sec.get("MathMage-D vs adaptive debate + program"))
            m[f"vFive{key}LeadAdaDebPCI"] = ci(sec.get("MathMage-D vs adaptive debate + program"))
            echo = sec.get("MathMage-D vs MathMage-D, revisions as independent responses")
            m[f"vEchoAblation{key}"] = pts(echo)
            m[f"vEchoAblation{key}CI"] = ci(echo)
            single = sec.get("MathMage-D vs MathMage-D, single revisions only")
            m[f"vFive{key}RoundGain"] = pts(single)
            m[f"vFive{key}RevPerUnit"] = (f"{b['revisions_per_unit']:.2f}" if b.get("revisions_per_unit") is not None
                                          else MISSING)
            m[f"vFive{key}MMSixteenPassed"] = WORD[sum(passes(c) for c in b["secondary_mm16"].values())]
            others = [c["estimate"] for n_, c in prim.items() if c and not n_.endswith("debate + program")]
            if others:
                m[f"vFive{key}LeadOthersMin"] = sgn(100 * min(others))
                m[f"vFive{key}LeadOthersMax"] = sgn(100 * max(others))
                m[f"vFive{key}OthersPassed"] = WORD[sum(passes(c) for n_, c in prim.items()
                                                        if c and not n_.endswith("debate + program"))]
            e3 = ((b.get("E3") or {}).get("matched") or {}).get("debate + program") or {}
            if e3.get("reachable") and e3.get("contrast"):
                m[f"vFive{key}DebMatched"] = pts(e3["contrast"])
                m[f"vFive{key}DebMatchedCI"] = ci(e3["contrast"])
                m[f"vFive{key}DebMatchedP"] = pval(e3["contrast"]["p"])
            e5 = (b.get("E5") or {}).get("MathMage-D vs debate + program")
            if e5:
                m[f"vFive{key}PooledDeb"], m[f"vFive{key}PooledDebCI"] = pts(e5), ci(e5)
                m[f"vFive{key}PooledDebP"] = pval(e5["p"])
            if md and meth.get("mu*"):
                m[f"vFive{key}MMSixteen"] = acc(meth["mu*"])
        m["vWavesFivePassed"] = f"{m.pop('_nSatPassed', '?')}~of~5; {m.pop('_nOpenPassed', '?')}~of~5"
        # both teams together, for the abstract and the introduction: MathMage's leads over the four non-debate
        # baselines (unsigned points) and how many of those eight survive Holm in their team's family
        allo = [(c, b) for b in w["teams"].values() for n_, c in b["primary"].items()
                if c and not n_.endswith("debate + program")]
        if allo:
            m["vFiveLeadOthersMin"] = f"{100 * min(c['estimate'] for c, _ in allo):.1f}"
            m["vFiveLeadOthersMax"] = f"{100 * max(c['estimate'] for c, _ in allo):.1f}"
            m["vFiveOthersPassed"] = WORD[sum(passes(c) for c, _ in allo)]
            m["vFiveOthersN"] = WORD[len(allo)]
        wb = R.get("wave5_b")
        if wb and wb is not w:                            # batch b alone (prespecified report): Holm passes per team
            for team, key in (("sat26", "Sat"), ("lane", "Open")):
                bb = wb["teams"].get(team)
                if bb:
                    m[f"vFive{key}PassedB"] = WORD[sum(passes(c) for c in bb["primary"].values())]
        shares = [100 * b["methods"]["MathMage-D"]["cost"] / b["methods"]["debate + program"]["cost"]
                  for b in w["teams"].values() if b["methods"].get("MathMage-D") and b["methods"].get("debate + program")]
        if shares:
            m["vFiveShareDebPMin"], m["vFiveShareDebPMax"] = f"{min(shares):.0f}", f"{max(shares):.0f}"
    par = R.get("parity")
    if par:
        passed = tot = 0
        for key, b in par["sets"].items():
            for c in b["contrasts"].values():
                tot += 1
                passed += passes(c)
        m["vWavesParityTwoPassed"] = f"{passed} of {tot}"
        m["vParTwoPassed"] = f"{passed} of {tot}"
    sets = (MDS.get("sets") or {})
    if sets:
        deb = {k: b["contrasts"].get("MathMage-D vs debate + program") for k, b in sets.items()}
        held = [deb[k]["estimate"] for k in ("E1", "sat216", "E2", "open1968") if deb.get(k)]
        if held:
            m["vHeldDebMin"], m["vHeldDebMax"] = sgn(100 * min(held)), sgn(100 * max(held))
        if deb.get("fresh26"):
            m["vDevSatLeadDeb"], m["vDevSatLeadDebCI"] = pts(deb["fresh26"]), ci(deb["fresh26"])
        if deb.get("fresh_open"):
            m["vDevOpenLeadDeb"], m["vDevOpenLeadDebCI"] = pts(deb["fresh_open"]), ci(deb["fresh_open"])
        # the four held-out sets only: the fourth wave's fresh sets are the revision term's development data
        shares = [b["methods"]["MathMage-D"]["cost"] / b["methods"]["debate + program"]["cost"]
                  for k, b in sets.items() if k in ("E1", "sat216", "E2", "open1968")
                  and b["methods"].get("debate + program")]
        if shares:
            m["vSetsShareMin"], m["vSetsShareMax"] = f"{100 * min(shares):.0f}", f"{100 * max(shares):.0f}"
        for rule, tag in (("program first", "PF"), ("weighted vote + program", "WV"), ("USC + program", "USCP"),
                          ("MoA + program", "MoAP"), ("vote", "Vote")):
            vals = [b["contrasts"][f"MathMage-D vs {rule}"]["estimate"] for b in sets.values()
                    if "estimate" in (b["contrasts"].get(f"MathMage-D vs {rule}") or {})]
            if vals:
                m[f"vGap{tag}Min"], m[f"vGap{tag}Max"] = sgn(100 * min(vals)), sgn(100 * max(vals))
        revs = [b["revisions_per_unit"] for b in sets.values()]
        m["vSetsRevMin"], m["vSetsRevMax"] = f"{min(revs):.2f}", f"{max(revs):.2f}"
    # ---- every problem each method ran on (post hoc pooled; v8_holistic.py)
    for scope, key in (("all", "All"), ("oos", "Oos")):
        s = (HOL.get("scopes") or {}).get(scope)
        if not s:
            continue
        m[f"v{key}N"] = f"{s['n_problems']:,}"
        m[f"v{key}Units"] = f"{s['n_units']:,}"
        m[f"v{key}MM"] = acc(s["MathMage"])
        meth = s["methods"]
        fam = [n for _, n in HOLROWS if n in meth]
        leads = [meth[n]["contrast"]["estimate"] for n in fam]
        m[f"v{key}LeadMin"], m[f"v{key}LeadMax"] = sgn(100 * min(leads)), sgn(100 * max(leads))
        m[f"v{key}Passed"] = WORD[sum(passes(meth[n]["contrast"]) for n in fam + ["mu*"] if n in meth)]
        m[f"v{key}Compared"] = WORD[len(fam) + ("mu*" in meth)]
        for name, tag in (("vote", "Vote"), ("SC", "SC"), ("program first", "PF"), ("weighted vote + program", "WV"),
                          ("USC + program", "USCP"), ("MoA + program", "MoAP"), ("debate + program", "Deb"),
                          ("adaptive debate + program", "AdaDeb"), ("mu*", "MMSixteen")):
            b = meth.get(name)
            if not b:
                continue
            m[f"v{key}Lead{tag}"], m[f"v{key}Lead{tag}CI"] = pts(b["contrast"]), ci(b["contrast"])
            m[f"v{key}Acc{tag}"] = acc(b["accuracy"])
            if b.get("cost_ratio_geo"):
                m[f"v{key}Share{tag}"] = f"{100 / b['cost_ratio_geo']:.0f}"     # MathMage's cost, % of the baseline's
            if "holm_p" in b["contrast"]:
                m[f"v{key}Holm{tag}"] = pval(b["contrast"]["holm_p"])
        others = [meth[n]["contrast"]["estimate"] for n in ("vote", "SC", "USC + program", "MoA + program") if n in meth]
        if others:
            m[f"v{key}LeadFamMin"], m[f"v{key}LeadFamMax"] = sgn(100 * min(others)), sgn(100 * max(others))
        sc = meth.get("SC")
        if sc:
            m[f"v{key}NSC"] = f"{sc['n_problems']:,}"
        ahead = [(meth[n].get("sets_ahead"), meth[n].get("sets_n")) for n in fam if meth[n].get("sets_n")]
        if ahead:
            m[f"v{key}SetsAheadAll"] = WORD[sum(a == n_ for a, n_ in ahead)]     # families ahead on every set
            m[f"v{key}SetsAheadMin"] = WORD[min(a for a, _ in ahead)]
    # ---- the fifth wave's two plans
    v8dir = REPO / "runs/live_20261018/program_v8"
    for tag, name in (("b", "plan_v8b.json"), ("c", "plan_v8c.json")):
        path = v8dir / name
        if path.exists():
            plan = json.loads(path.read_text(encoding="utf-8"))
            from datetime import datetime as _dt
            when = _dt.fromisoformat(plan["created_at_utc"].replace("Z", "+00:00"))
            m[f"vPlan{tag.upper()}Hash"] = plan["sha256"][:8]
            m[f"vPlan{tag.upper()}Time"] = f"{when.day} Nov {when:%H:%M}"
            m[f"vFiveN{tag}"] = str(len({u[0] if isinstance(u, list) else u
                                         for j in plan["jobs"].get("sat26", []) if j["id"].endswith("fresh_mm")
                                         for u in (j.get("units") or [])})) if any(
                j.get("units") for j in plan["jobs"].get("sat26", [])) else m.get(f"vFiveN{tag}", MISSING)
    # ---- the second wave's prespecified Holm family (H1-H3, 16 contrasts), as recorded
    v4 = load("v4_summary.json")
    if v4:
        tot = ok = 0

        def walk(d):
            nonlocal tot, ok
            if isinstance(d, dict):
                if "holm_p" in d and "estimate" in d:
                    tot += 1
                    ok += d["holm_p"] < 0.05 and d["estimate"] > 0
                    return
                for v in d.values():
                    walk(v)
        walk({k: v4[k] for k in ("H1", "H2", "H3") if k in v4})
        m["vWavesTwoPassed"] = f"{ok} of {tot}"
    # ---- study totals: the ledger (every commit, worst-case bookings kept) and the graded units on disk
    try:
        sys.path.insert(0, str(REPO))
        from mathmage.llm.ledger import BudgetLedger
        led = BudgetLedger().summary()
        by = led["by_experiment"]
        m["vParTwoCost"] = "\\$" + f"{by.get('v8_parity_open', 0) + by.get('v8_parity_sat', 0):.2f}"
        m["vFiveCost"] = "\\$" + f"{by.get('v8_fresh_open', 0) + by.get('v8_fresh_sat', 0):.2f}"
        m["vTotalCost"] = "\\$" + f"{led['spent_total']:.2f}"
    except Exception as exc:                                   # noqa: BLE001 - the paper must still build
        print("ledger unavailable:", exc)
    v8 = REPO / "runs/live_20261018/program_v8"
    units = sum(1 for d in v8.glob("*/*/graded") for _ in d.glob("*.json"))
    # the third follow-up's reported units (plan v9b; the pilot and the fourth-wave fitting runs are not counted)
    v9 = REPO / "runs/live_20261018/program_v9"
    units += sum(1 for d in v9.glob("*/v9b_*/graded") for _ in d.glob("*.json"))
    m["vTotalUnits"] = f"{23952 + units:,}".replace(",", "{,}")
    fifth = set()
    for pkg in ("sat26",):
        for d in v8.glob(f"{pkg}/v8*_fresh_mm/graded"):
            for f in d.glob("*.json"):
                fifth.add(json.loads(f.read_text(encoding="utf-8"))["item_id"])
    m["vTotalProblems"] = str(677 + len(fifth))
    rep = (DEC.get("report") or {})
    pooled = rep.get("pooled (held-out + fifth wave)")
    if pooled:
        for name, tag in (("weigh, echo vs count", "EchoCount"), ("weigh, indep. vs count", "IndepCount"),
                          ("weigh, echo vs weigh, indep.", "EchoIndep")):
            c = pooled["contrasts"].get(name)
            m[f"vDec{tag}"], m[f"vDec{tag}CI"] = pts(c), ci(c)
            m[f"vDec{tag}P"] = pval(c["p"]) if c else MISSING
        m["vDecN"] = f"{pooled['n']:,}".replace(",", "{,}")
    # the same-revisions decomposition on the 2026 team: development set and fifth wave (prose in sec:why)
    for setname, tag in (("dev:sat26", "DevSat"), ("wave5:sat26", "FiveSat")):
        con = ((rep.get(setname) or {}).get("contrasts") or {})
        for name, t2 in (("weigh, echo vs count", "EchoCount"), ("weigh, indep. vs count", "IndepCount"),
                         ("weigh, echo vs weigh, indep.", "EchoIndep")):
            c = con.get(name)
            if c:
                m[f"vDec{tag}{t2}"], m[f"vDec{tag}{t2}CI"] = pts(c), ci(c)
    # post hoc: MathMage-D pooled over every out-of-sample unit (analysis/v8_pooled.py)
    for name, tag in (("debate + program", "Deb"), ("mu*", "MMSixteen"), ("USC + program", "USCP"),
                      ("MoA + program", "MoAP"), ("weighted vote + program", "WV"), ("posterior", "Post")):
        c = ((POOL.get("pooled") or {}).get(name) or {}).get("contrast")
        if c:
            m[f"vPool{tag}"], m[f"vPool{tag}CI"] = pts(c), ci(c)
    for setname, key in (("wave5:sat26", "Sat"), ("wave5:lane", "Open")):
        s = (POOL.get("per_set") or {}).get(setname) or {}
        c = (s.get("contrasts") or {}).get("weighted vote + program")
        if c:
            m[f"vFive{key}LeadWV"], m[f"vFive{key}LeadWVCI"] = pts(c), ci(c)
            m[f"vFive{key}CostWV"] = f"{s['cost_share']['weighted vote + program']:.1f}"
    if POOL.get("n_units"):
        m["vPoolN"] = f"{POOL['n_units']:,}".replace(",", "{,}")
    return m


DEFAULTS = ("vFiveN vFiveSatMD vFiveOpenMD vFiveSatPassed vFiveOpenPassed vFiveSatLeadDebP vFiveSatLeadDebPCI "
            "vFiveSatHolmDebP vFiveOpenLeadDebP vFiveOpenLeadDebPCI vFiveOpenHolmDebP vFiveSatLeadMin vFiveSatLeadMax "
            "vFiveOpenLeadMin vFiveOpenLeadMax vFiveSatShareDebP vFiveOpenShareDebP vFiveSatShareAdaDebP "
            "vFiveOpenShareAdaDebP vFiveSatLeadMMSixteen vFiveSatLeadMMSixteenCI vFiveOpenLeadMMSixteen "
            "vFiveOpenLeadMMSixteenCI vFiveSatRevisionGain vFiveOpenRevisionGain vFiveSatLeadAdaDebP "
            "vFiveSatLeadAdaDebPCI vFiveOpenLeadAdaDebP vFiveOpenLeadAdaDebPCI vEchoAblationSat vEchoAblationSatCI "
            "vEchoAblationOpen vEchoAblationOpenCI vFiveSatRoundGain vFiveOpenRoundGain vFiveSatRevPerUnit "
            "vFiveOpenRevPerUnit vFiveSatMMSixteenPassed vFiveOpenMMSixteenPassed vWavesFivePassed "
            "vWavesParityTwoPassed vParTwoPassed vHeldDebMin vHeldDebMax vDevSatLeadDeb vDevSatLeadDebCI "
            "vDevOpenLeadDeb vDevOpenLeadDebCI vSetsShareMin vSetsShareMax vGapPFMin vGapPFMax vGapWVMin vGapWVMax "
            "vGapUSCPMin vGapUSCPMax vGapMoAPMin vGapMoAPMax vGapVoteMin vGapVoteMax vSetsRevMin vSetsRevMax "
            "vDecEchoCount vDecEchoCountCI vDecEchoCountP vDecIndepCount vDecIndepCountCI vDecIndepCountP "
            "vDecEchoIndep vDecEchoIndepCI vDecEchoIndepP vDecN vParTwoCost vFiveCost vTotalCost vTotalUnits "
            "vTotalProblems vPlanBHash vPlanBTime vPlanCHash vPlanCTime vFiveNb vFiveNc vFiveSatLeadOthersMin vFiveSatLeadOthersMax vFiveSatOthersPassed vFiveSatDebMatched vFiveSatDebMatchedCI vFiveSatDebMatchedP vFiveSatPooledDeb vFiveSatPooledDebCI vFiveSatPooledDebP vFiveSatMMSixteen vFiveOpenLeadOthersMin vFiveOpenLeadOthersMax vFiveOpenOthersPassed vFiveOpenDebMatched vFiveOpenDebMatchedCI vFiveOpenDebMatchedP vFiveOpenPooledDeb vFiveOpenPooledDebCI vFiveOpenPooledDebP vFiveOpenMMSixteen vPoolDeb vPoolDebCI vPoolMMSixteen vPoolMMSixteenCI vPoolUSCP vPoolUSCPCI vPoolMoAP vPoolMoAPCI vPoolN vPoolWV vPoolWVCI vPoolPost vPoolPostCI vFiveSatLeadWV vFiveSatLeadWVCI vFiveSatCostWV vFiveOpenLeadWV vFiveOpenLeadWVCI vFiveOpenCostWV vDecDevSatEchoCount vDecDevSatEchoCountCI vDecDevSatIndepCount vDecDevSatIndepCountCI vDecDevSatEchoIndep vDecDevSatEchoIndepCI vDecFiveSatEchoCount vDecFiveSatEchoCountCI vDecFiveSatIndepCount vDecFiveSatIndepCountCI vDecFiveSatEchoIndep vDecFiveSatEchoIndepCI vFiveLeadOthersMin vFiveLeadOthersMax vFiveOthersPassed vFiveOthersN vFiveShareDebPMin vFiveShareDebPMax vFiveSatPassedB vFiveOpenPassedB vFiveSatDebPAcc vFiveOpenDebPAcc").split()


def write_block(text, m):
    start = re.search(r"^% -+ v8 numbers \(BEGIN[^\n]*\n", text, flags=re.M)
    end = re.search(r"^% -+ v8 numbers \(END\)", text, flags=re.M)
    if not start or not end:
        raise SystemExit("v8 macro markers not found")
    old = text[start.end():end.start()]
    existing = dict(re.findall(r"\\newcommand\{\\(v\w+)\}\{(.*)\\xspace\}", old))
    for k in DEFAULTS:
        existing.setdefault(k, MISSING)
    existing.update(m)
    body = "".join(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}\n" for k, v in existing.items())
    return text[:start.end()] + body + text[end.start():]


# ----------------------------------------------------------------------------- parity on every set (tab:parity2)
V7 = load("v7_results.json")
PAR_SETS = (("E1", "E$_1$ (SAT-style)"), ("sat216", "SAT-style MathArena"), ("fresh26", "2026, fourth wave"),
            ("E2", "E$_2$ (open-weight)"), ("open1968", "Open-weight MathArena"), ("fresh_open", "Open-weight, fourth wave"))


def _mm16_parity(key, base):
    """MathMage-16 at mu* vs the program-augmented baseline, with its prespecified Holm p."""
    if key in ("fresh26", "fresh_open"):
        block = ((V7.get("parity") or {}).get("P1" if key == "fresh26" else "P2") or {})
        return (block.get("contrasts") or {}).get(f"mu* vs {base} + program")
    block = ((R.get("parity") or {}).get("sets") or {}).get(key) or {}
    name = f"mu* vs {base} + program"
    if base == "debate" and key in ("E1", "sat216"):
        return (block.get("secondary") or {}).get("mu* vs debate + program (o3-mini fixed)")
    return (block.get("contrasts") or {}).get(name)


def table_parity2():
    lines = []
    for key, label in PAR_SETS:
        lines.append(rf"    \multicolumn{{7}}{{@{{}}l}}{{\textit{{{label}}}}} \\")
        mds = ((MDS.get("sets") or {}).get(key) or {})
        for base, short in (("USC", "USC"), ("MoA", "MoA"), ("debate", "Debate")):
            orig = (((NC.get("E") or {}).get(key) or {}).get(base) or {}).get("baseline")
            plus = (mds.get("methods") or {}).get(f"{base} + program")
            c16 = _mm16_parity(key, base)
            cmd = (mds.get("contrasts") or {}).get(f"MathMage-D vs {base} + program")
            gain = sgn(100 * (plus["macro"] - orig["macro"])) if orig and plus else MISSING
            h = (("Holm " + pval(c16["holm_p"])) if c16 and "holm_p" in c16 else (pval(c16["p"]) + r"$^\ddagger$")
                 if c16 and "p" in c16 else MISSING)
            lines.append(rf"    \quad {short} & {acc(orig)} & {acc(plus)} & {gain} & {pts(c16)} {ci(c16)} & {h} & "
                         rf"{pts(cmd)} {ci(cmd)} \\")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- newer problems (tab:post-cutoff)
def table_post_cutoff():
    A = NC.get("A") or {}
    blocks = A.get("blocks") or {}
    inter = (A.get("interactions") or {}).get("sat216", {}).get("contrasts", {})
    new, old = blocks.get("strict93") or {}, blocks.get("april123") or {}
    rows = (("Majority vote", "vote"), ("Self-consistency", "SC"), ("Universal SC", "USC"), ("Debate", "debate"),
            ("Mixture-of-agents", "MoA"), ("Program first", "program first"),
            ("Weighted vote + prog.", "weighted vote + program"), (r"\mm w/o rev. ($\mus$)", "mu*"))
    lines = []
    for label, name in rows:
        a, b = (new.get("methods") or {}).get(name), (old.get("methods") or {}).get(name)
        ln, lo = (new.get("mu_star_minus") or {}).get(name), (old.get("mu_star_minus") or {}).get(name)
        it = inter.get(name)
        lines.append(rf"    {label} & {acc(a)} & {acc(b)} & {pts(ln) if ln else '--'} & {pts(lo) if lo else '--'} & "
                     rf"{(pts(it) + ' ' + ci(it)) if it else '--'} \\")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- every fifth-wave contrast (tab:wave5-all)
def _cell(c, with_p=True):
    if not c or "estimate" not in c:
        return "--", "--"
    p = (("Holm " + pval(c["holm_p"])) if "holm_p" in c else pval(c["p"])) if with_p else ""
    return f"{pts(c)} {ci(c)}", p


def table_wave5_all():
    w = wave5_block()
    if not w:
        return r"    \multicolumn{5}{@{}l}{\textbf{??}} \\"
    t = w["teams"]
    sat, lane = t.get("sat26", {}), t.get("lane", {})
    sc = {"sat26": "SC@5 (GPT-5-mini)", "lane": "SC@5 (pooled seeds)"}

    def row(label, getter):
        a, pa = _cell(getter("sat26"))
        b, pb = _cell(getter("lane"))
        return f"    \\quad {label} & {a} & {pa} & {b} & {pb} \\\\"
    lines = [r"    \multicolumn{5}{@{}l}{\textit{Primary: \textup{\mm} $-$ baseline, Holm across each team's five}} \\"]
    for label, name in (("Majority vote", "vote"), ("Strongest member, SC@5", "SC"), ("USC + program", "USC + program"),
                        ("MoA + program", "MoA + program"), ("Debate + program", "debate + program")):
        lines.append(row(label, lambda k, n=name: t.get(k, {}).get("primary", {}).get(
            f"MathMage-D vs {sc[k] if n == 'SC' else n}")))
    lines.append(r"    \multicolumn{5}{@{}l}{\textit{Secondary: \textup{\mm} without revision $-$ baseline, its own Holm family}} \\")
    for label, name in (("Majority vote", "vote"), ("Strongest member, SC@5", "SC"), ("USC + program", "USC + program"),
                        ("MoA + program", "MoA + program"), ("Debate + program", "debate + program")):
        lines.append(row(label, lambda k, n=name: t.get(k, {}).get("secondary_mm16", {}).get(
            f"mu* vs {sc[k] if n == 'SC' else n}")))
    lines.append(r"    \multicolumn{5}{@{}l}{\textit{Secondary: \textup{\mm} $-$ variant (unadjusted)}} \\")
    for label, key in (("\\mm without revision ($\\mus$)", "MathMage-D vs mu*"),
                       ("\\mm without revision, at $\\mu_D$", "MathMage-D vs MathMage-16 at mu_D"),
                       ("Adaptive debate + program", "MathMage-D vs adaptive debate + program"),
                       ("Single revisions only", "MathMage-D vs MathMage-D, single revisions only"),
                       ("At $\\mu=0$", "MathMage-D vs MathMage-D at mu = 0"),
                       ("Revisions as independent responses",
                        "MathMage-D vs MathMage-D, revisions as independent responses")):
        lines.append(row(label, lambda k, kk=key: t.get(k, {}).get("secondary", {}).get(kk)))
    lines.append(r"    \multicolumn{5}{@{}l}{\textit{Secondary: \textup{\mm} on its price curve at the baseline's cost (unadjusted)}} \\")
    for label, name in (("Majority vote", "vote"), ("Strongest member, SC@5", "SC"), ("USC + program", "USC + program"),
                        ("MoA + program", "MoA + program"), ("Debate + program", "debate + program"),
                        ("Adaptive debate + program", "adaptive debate + program")):
        def matched(k, n=name):
            mt = ((t.get(k, {}).get("E3") or {}).get("matched") or {}).get(sc[k] if n == "SC" else n)
            return mt.get("contrast") if mt and mt.get("reachable") else None
        lines.append(row(label, matched))
    lines.append(r"    \multicolumn{5}{@{}l}{\textit{Secondary: pooled with the fourth wave (development data)}} \\")
    lines.append(row("Debate + program", lambda k: (t.get(k, {}).get("E5") or {}).get("MathMage-D vs debate + program")))
    wb = R.get("wave5_b")
    if wb and wb is not w:
        lines.append(r"    \multicolumn{5}{@{}l}{\textit{Batch b alone (prespecified report)}} \\")
        for label, name in (("Majority vote", "vote"), ("Strongest member, SC@5", "SC"),
                            ("USC + program", "USC + program"), ("MoA + program", "MoA + program"),
                            ("Debate + program", "debate + program")):
            lines.append(row(label, lambda k, n=name: wb["teams"].get(k, {}).get("primary", {}).get(
                f"MathMage-D vs {sc[k] if n == 'SC' else n}")))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- the ladder's last steps (tab:ladder)
def table_ladder_rev():
    """+ peer revision and MathMage, per set, after the static stage-0 ladder rows (same units as tab:sets)."""
    sets = MDS.get("sets") or {}
    gains, accs, costs = [], [], []
    for key, _ in SIX:
        b = sets.get(key)
        if not b:
            gains.append("--"), accs.append("--"), costs.append("--")
            continue
        md, mu, vote = b["methods"].get("MathMage-D"), b["methods"].get("mu*"), b["methods"].get("vote")
        dev = r"$^\dagger$" if key in ("fresh26", "fresh_open") else ""
        g = 100 * (md["macro"] - mu["macro"])
        colour = "gain" if g >= 0 else "loss"
        gains.append(rf"\textcolor{{{colour}}}{{{sgn(g)}}}{dev}")
        accs.append(rf"{100 * md['macro']:.1f}{dev}")
        costs.append(f"{md['cost'] / vote['cost']:.2f}")
    return "\n".join([r"    + peer revision ($\mu_D$) & " + " & ".join(gains) + r" \\",
                       r"    \shadeMM \mm & " + " & ".join(accs) + r" \\",
                       r"    \midrule",
                       r"    \mm's cost ($\times$ voting) & " + " & ".join(costs) + r" \\"])


# ----------------------------------------------------------------------------- every problem (tab:holistic)
HOLROWS = (("Majority vote", "vote"), ("Self-consistency", "SC"), ("Program first", "program first"),
           ("Weighted vote + prog.", "weighted vote + program"), ("USC + program", "USC + program"),
           ("MoA + program", "MoA + program"), ("Debate + program", "debate + program"),
           ("Adaptive debate + prog.", "adaptive debate + program"))


def table_holistic(scope="all", with_oos=True):
    """One row per baseline: accuracy, MathMage's paired lead [CI] (and, for the all-problems scope, the lead out of
    sample only), cost relative to MathMage. Stars: Holm over the nine comparisons of that scope."""
    s = (HOL.get("scopes") or {}).get(scope)
    oos = (HOL.get("scopes") or {}).get("oos") if with_oos and scope != "oos" else None
    if not s:
        return r"    \multicolumn{4}{c}{\textbf{??}} \\"

    def star(c):
        return r"\sigb" if c.get("holm_p", 1) < 0.05 and c["estimate"] > 0 else ""

    def oos_cell(name):
        if oos is None:
            return ""
        b = oos["methods"].get(name)
        if not b:
            return " & --"
        c = b["contrast"]
        return rf" & {sgn(100 * c['estimate'])}{star(c)}"

    def sets_cell(b):
        if oos is None:
            return ""
        return rf" & {b.get('sets_ahead', '?')}/{b.get('sets_n', '?')}"

    lines = []
    for label, name in HOLROWS + (("\\quad without revision", "mu*"),):
        b = s["methods"].get(name)
        if not b:
            continue
        if name == "mu*":
            lines.append(r"    \midrule")
            lines.append(rf"    \shadeMM \mm & \textbf{{{acc(s['MathMage'])}}} & {' & & ' if oos is not None else ''}& 1.00 \\")
        c = b["contrast"]
        lines.append(rf"    {label} & {acc(b['accuracy'])} & \dv{{{sgn(100 * c['estimate'])}}}{star(c)}"
                     rf"\civ{{{ci(c)}}}{sets_cell(b)}{oos_cell(name)} & {b['cost_ratio_geo']:.2f} \\")
        if name in ("SC", "weighted vote + program", "debate + program"):
            lines.append(r"    \addlinespace[1pt]")
    return "\n".join(lines)


def table_holistic_oos():
    return table_holistic("oos", with_oos=False)


TABLES = {"tab-sets": table_sets, "tab-wave5": table_wave5, "tab-same-revisions": table_same_revisions,
          "tab-parity2": table_parity2, "tab-post-cutoff": table_post_cutoff, "tab-wave5-all": table_wave5_all,
          "tab-holistic": table_holistic, "tab-holistic-oos": table_holistic_oos, "tab-ladder-rev": table_ladder_rev}


def write_tables(text):
    for name, fn in TABLES.items():
        pattern = re.compile(rf"(%% BEGIN v8:{re.escape(name)}\n)(.*?)(\s*%% END v8:{re.escape(name)})", flags=re.S)
        if pattern.search(text):
            body = fn()
            text = pattern.sub(lambda mo: mo.group(1) + body + "\n" + mo.group(3).lstrip(), text)
    return text


def main():
    m = macros()
    for path in map(Path, sys.argv[1:]):
        raw = path.read_bytes()
        crlf = b"\r\n" in raw
        text = raw.decode("utf-8").replace("\r\n", "\n")
        text = write_tables(write_block(text, m))
        if crlf:
            text = text.replace("\n", "\r\n")
        path.write_bytes(text.encode("utf-8"))
        print(f"{path.name}: {len(m)} v8 macros computed")
    for k, v in sorted(m.items()):
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
