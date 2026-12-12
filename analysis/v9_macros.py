"""Write the v9 numbers and generated tables into the paper (no API calls).

    python analysis/v9_macros.py <path to main.tex> [<path to main_preprint.tex> ...]

Reads results/tables/{v8_results,v9_results}.json and replaces, in each file:
  - the macro block between "% ---- v9 numbers (BEGIN ...)" and "% ---- v9 numbers (END)";
  - the body of every generated table between "%% BEGIN v9:<name>" and "%% END v9:<name>".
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
TEAMS = ("sat26", "lane")
TAG = {"sat26": "Sat", "lane": "Open"}


def load(name):
    path = T / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


R8, R9 = load("v8_results.json"), load("v9_results.json")
W5 = (R8.get("wave5") or {}).get("teams", {})
W9 = R9.get("teams", {})


def sgn(x, d=1):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.{d}f}"


def pts(c, d=1):
    return sgn(100 * c["estimate"], d) if c and "estimate" in c else MISSING


def ci(c, d=1):
    return f"[{sgn(100 * c['low'], d)}, {sgn(100 * c['high'], d)}]" if c and "low" in c else MISSING


def holm_pass(c):
    return bool(c) and "holm_p" in c and c["holm_p"] < 0.05 and c["estimate"] > 0


def pct(x, d=1):
    return f"{100 * x:.{d}f}" if x is not None else MISSING


# ----------------------------------------------------------------------------- the fifth wave's methods
# (row label, source, key in its methods dict, key of MathMage-D's prespecified contrast or None, shade, spacer after)
ROWS = (
    ("Majority vote", "v8", "vote", "MathMage-D vs vote", "ref", False),
    ("Strongest SC@5", "v8", "SC", "MathMage-D vs SC", "", False),
    ("CISC", "v9", "CISC", "MathMage-D vs CISC", "", False),
    ("PoT self-consistency", "v9", "PoT self-consistency", "MathMage-D vs PoT self-consistency", "", False),
    ("Weighted vote + prog.", "v8", "weighted vote + program", None, "", True),
    ("USC + program", "v8", "USC + program", "MathMage-D vs USC + program", "", False),
    ("MoA + program", "v8", "MoA + program", "MathMage-D vs MoA + program", "", False),
    ("Self-MoA", "v9", "Self-MoA", "MathMage-D vs Self-MoA", "", False),
    ("ReConcile + program", "v9", "ReConcile + program", "MathMage-D vs ReConcile + program", "", True),
    ("Debate + program", "v8", "debate + program", "MathMage-D vs debate + program", "", False),
    (r"\quad two rounds", "v9", "Debate + program, 2 rounds", "MathMage-D vs Debate + program, 2 rounds", "", False),
    (r"\quad three rounds", "v9", "Debate + program, 3 rounds", "MathMage-D vs Debate + program, 3 rounds", "", False),
    ("Adaptive debate + prog.", "v8", "adaptive debate + program", None, "", True),
    ("Self-Refine", "v9", "Self-Refine", "MathMage-D vs Self-Refine", "", False),
    ("Dynamic Cheatsheet", "v9", "Dynamic Cheatsheet", "MathMage-D vs Dynamic Cheatsheet", "", False),
    ("Xolver + program", "v9", "Xolver + program", "MathMage-D vs Xolver + program", "", "mid"),
    (r"\mm", "v8", "MathMage-D", None, "mm", False),
    (r"\quad without revision", "v8", "mu*", None, "", False),
)
SC_NAME = {"sat26": "SC@5 (GPT-5-mini)", "lane": "SC@5 (pooled seeds)"}


def method(team, source, key):
    if source == "v8":
        b = W5.get(team) or {}
        name = SC_NAME[team] if key == "SC" else key
        return (b.get("methods") or {}).get(name)
    return ((W9.get(team) or {}).get("methods") or {}).get(key)


def contrast(team, source, key):
    if key is None:
        return None
    if source == "v8":
        b = W5.get(team) or {}
        name = key.replace("MathMage-D vs SC", f"MathMage-D vs {SC_NAME[team]}")
        return (b.get("primary") or {}).get(name)
    return ((W9.get(team) or {}).get("L") or {}).get(key)


def table_wave5():
    lines, best = [], {}
    for team in TEAMS:
        vals = [method(team, src, key) for _, src, key, _, _, _ in ROWS]
        best[team] = max((s["macro"] for s in vals if s), default=None)
    for label, src, key, ckey, shade, spacer in ROWS:
        cells = []
        for team in TEAMS:
            s, c = method(team, src, key), contrast(team, src, ckey)
            if not s:
                cells += [r"\mv{--}\nosd", "--"]
                continue
            v = f"{100 * s['macro']:.1f}"
            if best[team] is not None and abs(s["macro"] - best[team]) < 5e-4:
                v = rf"\textbf{{{v}}}"
            se = f"{100 * s['sd']:.1f}" if "sd" in s else "--"
            sd = rf"\pmsds{{{se}}}" if holm_pass(c) else rf"\pmsd{{{se}}}"
            cost = 1000 * s["cost"]
            cells += [rf"\mv{{{v}}}{sd}", f"{cost:.1f}" if team == "sat26" else f"{cost:.2f}"]
        prefix = {"ref": r"\shadeRef ", "mm": r"\shadeMM ", "": ""}[shade]
        lines.append(f"    {prefix}{label} & " + " & ".join(cells) + r" \\")
        if spacer == "mid":
            lines.append(r"    \midrule")
        elif spacer:
            lines.append(r"    \addlinespace[1pt]")
    return "\n".join(lines)


def table_lit_full():
    """Appendix: every prespecified comparison of the fifth wave, with its interval, p and Holm p."""
    lines = []
    for label, src, key, ckey, _, _ in ROWS:
        if ckey is None:
            continue
        cells = []
        for team in TEAMS:
            c = contrast(team, src, ckey)
            s = method(team, src, key)
            if not c or not s:
                cells += ["--", "--", "--"]
                continue
            star = r"$^{\ast}$" if holm_pass(c) else ""
            cells += [f"{pts(c)}{star}", ci(c), f"{c['holm_p']:.3f}" if "holm_p" in c else "--"]
        fam = "5" if src == "v8" else "9"
        lines.append(f"    {label.replace(chr(92) + 'quad ', 'debate + program, ')} & {fam} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


def table_ladder():
    """The help ladder: rescue rate (and delivery) per rung, per team."""
    rows = (("Z0", "retry"), ("Z1", "deployed hint"), ("Z2", "informed hint"),
            ("Z3", "partial solution"), ("Z4 (recorded revision)", "peer revision"))
    lines = []
    for key, label in rows:
        cells = []
        for team in TEAMS:
            z = (W9.get(team) or {}).get("Z") or {}
            r = (z.get("rescue") or {}).get(key)
            d = (z.get("delivered") or {}).get(key.split(" ")[0]) if key != "Z4 (recorded revision)" else 1.0
            cells += [pct(r) if r is not None else "--", pct(d, 0) if d is not None else "--"]
        lines.append(f"    {key.split(' ')[0]} & {label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


TABLES = {"tab-wave5": table_wave5, "tab-lit-full": table_lit_full, "tab-ladder-zpd": table_ladder}


def _register_late_tables():
    TABLES["tab-zones"] = table_zones
    TABLES["tab-rescues"] = table_rescues


RESCUE_ROWS = ("vote", "SC@5", "CISC", "PoT self-consistency", "USC + program", "MoA + program", "Self-MoA",
               "ReConcile + program", "debate + program", "Debate + program, 2 rounds", "Debate + program, 3 rounds",
               "Self-Refine", "Dynamic Cheatsheet", "Xolver + program")
RESCUE_LABELS = {"vote": "Majority vote", "SC@5": "Strongest SC@5", "PoT self-consistency": "PoT self-consistency",
                 "Debate + program, 2 rounds": r"\quad two rounds", "Debate + program, 3 rounds": r"\quad three rounds",
                 "debate + program": "Debate + program"}


def table_rescues():
    """Runs MathMage-D answers correctly and each baseline does not, and the reverse (analysis/v9_cases.py)."""
    from decimal import ROUND_HALF_UP, Decimal
    data = load("v9_cases.json").get("teams") or {}

    def whole(x):
        return str(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    lines = []
    for key in RESCUE_ROWS:
        cells = []
        for team in TEAMS:
            x = ((data.get(team) or {}).get("rescues") or {}).get(key)
            cells += ([whole(x["rescued"]), whole(x["lost"]), f"{x['cost_ratio']:.2f}"] if x else ["--"] * 3)
        lines.append(f"    {RESCUE_LABELS.get(key, key)} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- macros
_CISC_PATH = REPO / "runs/live_20261018/program_v9/cisc_artifact.json"
CISC = json.loads(_CISC_PATH.read_text(encoding="utf-8")) if _CISC_PATH.exists() else {}
# every macro the text uses: those the analysis cannot yet compute print as ??
DEFAULTS = ("vNineSatCiscT vNineOpenCiscT vNineSatLitPassed vNineOpenLitPassed vNineSatLitPositive vNineOpenLitPositive "
            "vNineSatLitLeadMin vNineSatLitLeadMax vNineOpenLitLeadMin vNineOpenLitLeadMax vNineSatAllPassed "
            "vNineOpenAllPassed vNineSatAllPositive vNineOpenAllPositive vNineSatAllN vNineOpenAllN "
            "vNineSatZUnits vNineOpenZUnits vNineSatRescueRetry vNineSatRescueHint vNineSatRescueInformed "
            "vNineSatRescueWorked vNineSatRescueRevision vNineOpenRescueRetry vNineOpenRescueHint "
            "vNineOpenRescueInformed vNineOpenRescueWorked vNineOpenRescueRevision vNineSatWorkedVsRetry "
            "vNineSatWorkedVsRetryCI vNineOpenWorkedVsRetry vNineOpenWorkedVsRetryCI vNineSatZoneShareRight "
            "vNineOpenZoneShareRight vNineSatZoneDebMixed vNineSatZoneMDMixed vNineOpenZoneDebMixed "
            "vNineOpenZoneMDMixed vNineSatZoneMDWrong vNineOpenZoneMDWrong vNineSatZoneDebWrong "
            "vNineOpenZoneDebWrong vNineAllPositive vNineAllN vNineAllPassed vNineAllNegative vNineFrontierPairs "
            "vNineFrontierBelow vNineFrontierBelowSig vNineFrontierAbove vNineFrontierAboveCheaper "
            "vNineFrontierAboveSig vNineSatAllLeadMin vNineSatAllLeadMax vNineOpenAllLeadMin vNineOpenAllLeadMax "
            "vNineSatAllNegative vNineOpenAllNegative vNineSatPosLeadMin vNineOpenPosLeadMin vNineSatAllSigCI "
            "vNineOpenAllSigCI vNineSatAllSigAgainst vNineOpenAllSigAgainst vNineSatLeadReconcile "
            "vNineSatLeadReconcileCI vNineSatLeadDebTwo vNineSatLeadDebTwoCI vNineSatLeadDebThree "
            "vNineSatLeadDebThreeCI vNineSatShareReconcile vNineSatShareDebTwo vNineSatShareDebThree "
            "vNineOpenAccDebThree vNineOpenAccXolver vNineOpenLeadXolver vNineOpenLeadXolverCI "
            "vNineSatAccDebThree vNineSatAccReconcile vNineSatDebThreeMargin vNineOpenDebThreeMargin "
            "vNineSatXolverJudgeAcc vNineOpenXolverJudgeAcc vNineSatXolverJudgePass vNineOpenXolverJudgePass "
            "vNineSatXolverJudgePrec vNineOpenXolverJudgePrec vNineSatSRNoRewrite vNineOpenSRNoRewrite "
            "vNineSatSRFixed vNineOpenSRFixed vNineSatSRBroke vNineOpenSRBroke vNineSatDCWords vNineOpenDCWords "
            "vNineSatRCProgAcc vNineOpenRCProgAcc vNineSatRCProgLead vNineOpenRCProgLead").split()


def macros():
    m = {}
    for team in TEAMS:
        tc = (CISC.get("teams") or {}).get(team)
        if tc:
            m[f"vNine{TAG[team]}CiscT"] = f"{tc['T']:.1f}"
    for team in TEAMS:
        t = TAG[team]
        b9 = W9.get(team) or {}
        lits = [c for c in (b9.get("L") or {}).values() if c and "estimate" in c]
        if lits:
            m[f"vNine{t}LitPassed"] = str(sum(holm_pass(c) for c in lits))
            m[f"vNine{t}LitPositive"] = str(sum(c["estimate"] > 0 for c in lits))
            m[f"vNine{t}LitLeadMin"] = f"{100 * min(c['estimate'] for c in lits):.1f}"
            m[f"vNine{t}LitLeadMax"] = f"{100 * max(c['estimate'] for c in lits):.1f}"
        all_c = lits + [c for c in ((W5.get(team) or {}).get("primary") or {}).values() if c and "estimate" in c]
        if all_c:
            m[f"vNine{t}AllPassed"] = str(sum(holm_pass(c) for c in all_c))
            m[f"vNine{t}AllPositive"] = str(sum(c["estimate"] > 0 for c in all_c))
            m[f"vNine{t}AllNegative"] = str(sum(c["estimate"] < 0 for c in all_c))
            m[f"vNine{t}AllN"] = str(len(all_c))
            pos = [c["estimate"] for c in all_c if c["estimate"] > 0]
            m[f"vNine{t}AllLeadMin"] = f"{100 * min(c['estimate'] for c in all_c):.1f}"
            m[f"vNine{t}AllLeadMax"] = f"{100 * max(c['estimate'] for c in all_c):.1f}"
            if pos:
                m[f"vNine{t}PosLeadMin"] = f"{100 * min(pos):.1f}"
            neg = [-c["estimate"] for c in all_c if c["estimate"] < 0]
            m[f"vNine{t}DebThreeMargin"] = f"{100 * max(neg):.1f}" if neg else "0.0"
            m[f"vNine{t}AllSigCI"] = str(sum(c["low"] > 0 for c in all_c))
            m[f"vNine{t}AllSigAgainst"] = str(sum(c["high"] < 0 for c in all_c))
        for label, key in (("Xolver", "Xolver + program"), ("Reconcile", "ReConcile + program"),
                           ("DebThree", "Debate + program, 3 rounds"), ("DebTwo", "Debate + program, 2 rounds"),
                           ("SelfRefine", "Self-Refine"), ("DC", "Dynamic Cheatsheet"), ("SelfMoA", "Self-MoA"),
                           ("CISC", "CISC"), ("PoT", "PoT self-consistency")):
            c = (b9.get("L") or {}).get(f"MathMage-D vs {key}")
            s = (b9.get("methods") or {}).get(key)
            md = (b9.get("methods") or {}).get("MathMage-D")
            if c:
                m[f"vNine{t}Lead{label}"] = pts(c)
                m[f"vNine{t}Lead{label}CI"] = ci(c)
                m[f"vNine{t}Gap{label}"] = f"{abs(100 * c['estimate']):.1f}"
            if s:
                m[f"vNine{t}Acc{label}"] = pct(s["macro"])
                if md:
                    m[f"vNine{t}Share{label}"] = f"{100 * md['cost'] / s['cost']:.0f}"
        z = b9.get("Z") or {}
        if z:
            m[f"vNine{t}ZUnits"] = str(z["units"])
            for a, name in RUNGS.items():
                m[f"vNine{t}Rescue{name}"] = pct(z["rescue"][a])
                if a != "Z0":
                    m[f"vNine{t}Deliv{name}"] = pct(z["delivered"][a], 0)
            r4 = z["rescue"].get("Z4 (recorded revision)")
            m[f"vNine{t}RescueRevision"] = pct(r4) if r4 is not None else MISSING
            for k, name in CONTRASTS.items():
                for fam, suffix in (("primary", ""), ("secondary", ""), ("delivered_only", "Deliv")):
                    c = (z.get(fam) or {}).get(k)
                    if c:
                        m[f"vNine{t}{name}{suffix}"] = pts(c)
                        m[f"vNine{t}{name}{suffix}CI"] = ci(c)
                        if "holm_p" in c:
                            m[f"vNine{t}{name}Holm"] = f"{c['holm_p']:.3f}"
    zone_macros(m)
    # per-method diagnostics (appendix)
    for team in TEAMS:
        t = TAG[team]
        sec = (W9.get(team) or {}).get("secondary") or {}
        xj = sec.get("Xolver judge") or {}
        if xj:
            m[f"vNine{t}XolverJudgeAcc"] = pct(xj["accuracy"], 0)
            m[f"vNine{t}XolverJudgePass"] = pct(xj["pass_rate"], 0)
            if xj.get("precision") is not None:
                m[f"vNine{t}XolverJudgePrec"] = pct(xj["precision"], 0)
        sr = sec.get("Self-Refine") or {}
        if sr:
            m[f"vNine{t}SRNoRewrite"] = pct(sr.get("no_rewrite"), 0) if sr.get("no_rewrite") is not None else MISSING
            m[f"vNine{t}SRFixed"] = pct(sr.get("fixed"), 1) if sr.get("fixed") is not None else MISSING
            m[f"vNine{t}SRBroke"] = pct(sr.get("broke"), 1) if sr.get("broke") is not None else MISSING
        dc = sec.get("Dynamic Cheatsheet") or {}
        if dc:
            m[f"vNine{t}DCWords"] = f"{dc['mean_words']:,.0f}"
        rc = sec.get("ReConcile + program, the program voting") or {}
        if rc:
            m[f"vNine{t}RCProgAcc"] = pct(rc["macro"])
        rcc = sec.get("MathMage-D vs ReConcile, the program voting")
        if rcc:
            m[f"vNine{t}RCProgLead"] = pts(rcc)
    # the third follow-up's bill (ledger lines): its fifth-wave runs, and its fourth-wave fitting runs with the pilot
    try:
        sys.path.insert(0, str(REPO / "lanes" / "sat26"))
        from mathmage.llm.ledger import BudgetLedger
        by = BudgetLedger().summary()["by_experiment"]
        m["vNineCost"] = "\\$" + f"{sum(v for k, v in by.items() if k.startswith(('v9_base', 'v9_zpd'))):.2f}"
        m["vNineFitCost"] = "\\$" + f"{sum(v for k, v in by.items() if k.startswith(('v9_fit', 'v9_pilot'))):.2f}"
    except Exception as exc:  # noqa: BLE001 - the paper must still build
        print("ledger unavailable:", exc)
    # both teams together (the abstract): every prespecified comparison of the fifth wave
    both = []
    for team in TEAMS:
        both += [c for c in ((W9.get(team) or {}).get("L") or {}).values() if c and "estimate" in c]
        both += [c for c in ((W5.get(team) or {}).get("primary") or {}).values() if c and "estimate" in c]
    if both:
        m["vNineAllPositive"] = str(sum(c["estimate"] > 0 for c in both))
        m["vNineAllN"] = str(len(both))
        m["vNineAllPassed"] = str(sum(holm_pass(c) for c in both))
        m["vNineAllNegative"] = str(sum(c["estimate"] < 0 for c in both))
    # the two plans apart (the abstract): the fifth wave's own ten, and the eighteen the third follow-up added
    fifth = [c for team in TEAMS for c in ((W5.get(team) or {}).get("primary") or {}).values() if c and "estimate" in c]
    lit = [c for team in TEAMS for c in ((W9.get(team) or {}).get("L") or {}).values() if c and "estimate" in c]
    if fifth:
        m["vNineFivePositive"] = str(sum(c["estimate"] > 0 for c in fifth))
        m["vNineFiveN"] = str(len(fifth))
        m["vNineFivePassed"] = str(sum(holm_pass(c) for c in fifth))
    if lit:
        words = "zero one two three four five six seven eight nine ten eleven twelve".split()
        m["vNineLitPositive"] = str(sum(c["estimate"] > 0 for c in lit))
        m["vNineLitN"] = str(len(lit))
        m["vNineLitPassed"] = str(sum(holm_pass(c) for c in lit))
        m["vNineLitPassedWord"] = words[int(m["vNineLitPassed"])] if int(m["vNineLitPassed"]) < len(words) \
            else m["vNineLitPassed"]
    fr = load("v9_frontier.json").get("summary") or {}
    if fr:
        m["vNineFrontierPairs"] = str(fr["pairs"])
        m["vNineFrontierBelow"] = str(fr["below"])
        m["vNineFrontierBelowSig"] = str(fr["below_significant"])
        m["vNineFrontierAbove"] = str(fr["above"])
        m["vNineFrontierAboveCheaper"] = str(fr["above_cheaper"])
        m["vNineFrontierAboveSig"] = str(fr["above_significant"])
    return m


ZONES = {"all right": "Right", "mixed": "Mixed", "all wrong": "Wrong"}
ZONE_METHODS = {"MathMage-D": "MD", "Debate + program, 1 round": "Deb", "Stage-0 posterior": "Stage"}


def zone_macros(m):
    for team in TEAMS:
        t = TAG[team]
        z = (W9.get(team) or {}).get("zones") or {}
        for zone, zn in ZONES.items():
            n = (z.get("share") or {}).get(zone)
            if n is not None:
                m[f"vNine{t}ZoneN{zn}"] = f"{n:,}"
            for name, mn in ZONE_METHODS.items():
                cell = (z.get(name) or {}).get(zone)
                if cell:
                    m[f"vNine{t}Zone{mn}{zn}"] = pct(cell["accuracy"])
                    if name == "MathMage-D" and cell.get("extra_share") is not None:
                        m[f"vNine{t}ZoneShare{zn}"] = f"{100 * cell['extra_share']:.0f}"
                        m[f"vNine{t}ZoneRev{zn}"] = f"{cell['revisions']:.2f}"
                    if name == "Debate + program, 1 round":
                        m[f"vNine{t}ZoneDebCost{zn}"] = f"{1000 * cell['extra_cost']:.1f}" if team == "sat26" \
                            else f"{1000 * cell['extra_cost']:.2f}"
                    if name == "MathMage-D":
                        m[f"vNine{t}ZoneMDCost{zn}"] = f"{1000 * cell['extra_cost']:.1f}" if team == "sat26" \
                            else f"{1000 * cell['extra_cost']:.2f}"
    # what MathMage-D buys before revising, per unit and zone (analysis/v9_zone_actions.py)
    path = T / "v9_zone_actions.json"
    acts = json.loads(path.read_text(encoding="utf-8")).get("teams", {}) if path.exists() else {}
    for team in TEAMS:
        t = TAG[team]
        for zone, zn in ZONES.items():
            cell = (acts.get(team) or {}).get(zone) or {}
            if cell.get("actions_per_unit") is None:
                continue
            m[f"vNine{t}ZoneAct{zn}"] = f"{cell['actions_per_unit']:.2f}"
            per = cell.get("per_unit") or {}
            m[f"vNine{t}ZoneProg{zn}"] = f"{per.get('tool_alt', 0.0):.2f}"
            m[f"vNine{t}ZoneJudge{zn}"] = f"{per.get('judge', 0.0):.2f}"
            m[f"vNine{t}ZoneAttempt{zn}"] = f"{per.get('sample', 0.0) + per.get('diversify', 0.0):.2f}"


def table_zones():
    """Accuracy and extra cost per 1,000 problems by stage-0 zone (descriptive)."""
    lines = []
    labels = {"all right": "every member right", "mixed": "some member right", "all wrong": "no member right"}
    for zone, label in labels.items():
        cells = []
        for team in TEAMS:
            z = (W9.get(team) or {}).get("zones") or {}
            n = (z.get("share") or {}).get(zone)
            md = (z.get("MathMage-D") or {}).get(zone)
            deb = (z.get("Debate + program, 1 round") or {}).get(zone)
            st = (z.get("Stage-0 posterior") or {}).get(zone)
            if not (md and deb and st):
                cells += ["--"] * 5
                continue
            f = (lambda x: f"{1000 * x:.1f}") if team == "sat26" else (lambda x: f"{1000 * x:.2f}")
            cells += [f"{n:,}", pct(st["accuracy"]), pct(md["accuracy"]), pct(deb["accuracy"]),
                      f"{f(md['extra_cost'])} / {f(deb['extra_cost'])}"]
        lines.append(f"    {label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


RUNGS = {"Z0": "Retry", "Z1": "Hint", "Z2": "Informed", "Z3": "Worked"}
CONTRASTS = {"Z2 - Z0": "InformedVsRetry", "Z3 - Z0": "WorkedVsRetry", "Z2 - Z1": "InformedVsHint",
             "Z1 - Z0": "HintVsRetry", "Z3 - Z1": "WorkedVsHint", "Z3 - Z2": "WorkedVsInformed"}


def write_block(text, m):
    start = re.search(r"^% -+ v9 numbers \(BEGIN[^\n]*\n", text, flags=re.M)
    end = re.search(r"^% -+ v9 numbers \(END\)", text, flags=re.M)
    if not start or not end:
        raise SystemExit("v9 macro markers not found")
    old = text[start.end():end.start()]
    existing = dict(re.findall(r"\\newcommand\{\\(v\w+)\}\{(.*)\\xspace\}", old))
    used = set(re.findall(r"\\(vNine[A-Za-z]+)", text[:start.start()] + text[end.end():]))
    for k in list(DEFAULTS) + sorted(used):
        existing.setdefault(k, MISSING)
    existing.update(m)
    body = "".join(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}\n" for k, v in existing.items())
    return text[:start.end()] + body + text[end.start():]


def write_tables(text):
    for name, fn in TABLES.items():
        pattern = re.compile(rf"(%% BEGIN v9:{re.escape(name)}\n)(.*?)(\s*%% END v9:{re.escape(name)})", flags=re.S)
        if pattern.search(text):
            body = fn()
            text = pattern.sub(lambda mo: mo.group(1) + body + "\n" + mo.group(3).lstrip(), text)
    return text


def main():
    _register_late_tables()
    m = macros()
    for path in map(Path, sys.argv[1:]):
        raw = path.read_bytes()
        crlf = b"\r\n" in raw
        text = raw.decode("utf-8").replace("\r\n", "\n")
        text = write_tables(write_block(text, m))
        if crlf:
            text = text.replace("\n", "\r\n")
        path.write_bytes(text.encode("utf-8"))
        print(f"{path.name}: {len(m)} v9 macros computed")
    for k, v in sorted(m.items()):
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
