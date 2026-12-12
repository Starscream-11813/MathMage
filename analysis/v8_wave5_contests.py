"""Per-contest accuracy of every fifth-wave method (descriptive; no API calls).

    python analysis/v8_wave5_contests.py <path to main.tex>

Reads the recorded fifth-wave rows (batches b and c) and the saved per-unit outcomes, and writes the body of the
appendix table tab:wave5-contests between "%% BEGIN v8:tab-wave5-contests" and "%% END v8:tab-wave5-contests" in
main.tex. Each cell is the accuracy (%) on one contest's problems, seeds pooled on the open-weight team; the last
column is the macro average over the six contest cells, which must equal Table 1.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    sys.path.insert(0, str(p))
OUT_T = REPO / "results/tables"
CONTESTS = (("purple_comet_2026", "Purple Comet"), ("hmmt_nov_2026_guts", "HMMT Nov.\\ Guts"),
            ("hmmt_nov_2026", "HMMT Nov.\\ other"), ("pmo_2025", "PMO"), ("nysml_2026", "NYSML"),
            ("cmm_2026", "CMM"))


def per_contest(units):
    by = {}
    for u in units:
        by.setdefault(u["benchmark"], []).append(float(u["final_correct"]))
    cells = [100 * float(np.mean(by[c])) if by.get(c) else None for c, _ in CONTESTS]
    macro = float(np.mean([x for x in cells if x is not None]))
    return cells, macro


def main():
    import v6_results as V6R
    import v8_results as R8
    V4R = V6R.V4R
    reg = R8.Registry8(V6R.Registry6())
    lines = []
    for package, team, members in (("sat26", "2026 team", ("GPT-5-mini (low)", "Claude Haiku 4.5", "DeepSeek-V3")),
                                   ("lane", "Open-weight team", ("single sample (mean of 3)",))):
        rows = R8.wave5_rows(package, ("b", "c"))
        _k, _l, art_rel = R8.WAVE5_STUDY[package]
        art = json.loads((REPO / "runs/live_20261018" / art_rel).read_text(encoding="utf-8"))
        study = V6R.SAT26 if package == "sat26" else V6R.OPEN
        m = V4R.mathmage_methods(rows, study, art, reg)
        w = json.loads((OUT_T / "v8_wave5_units" / f"{package}_bc.json").read_text(encoding="utf-8"))
        if package == "sat26":
            sc = [R8.unit_of(r, r["final_correct"], r["resource_cost_usd"])
                  for r in R8.wave5_job(package, "sc_best", ("b", "c")).values()]
        else:
            sc = V4R.pooled_sc(rows, reg, [5])[5]
        order = [(name if name != "single sample (mean of 3)" else "One member (mean of 3)", m[name]) for name in members]
        order += [("Program", m["program"]), ("Majority vote", m["vote"]),
                  ("Weighted vote + program", m["weighted vote + program"]), ("Strongest SC@5", sc),
                  ("USC + program", w["USC + program"]), ("MoA + program", w["MoA + program"]),
                  ("Debate + program", w["debate + program"]),
                  ("Adaptive debate + program", w["adaptive debate + program"]),
                  (r"\mm without revision ($\mus$)", w["mu*"]), (r"\mm", w["MathMage-D"])]
        n = {c: len({u["item_id"] for u in w["MathMage-D"] if u["benchmark"] == c}) for c, _ in CONTESTS}
        lines.append(rf"    \multicolumn{{8}}{{@{{}}l}}{{\textit{{{team}}}}} \\")
        for label, units in order:
            cells, macro = per_contest(units)
            label = label.replace("GPT-5-mini (low)", "GPT-5-mini").replace("(low)", "")
            row = " & ".join("--" if x is None else f"{x:.1f}" for x in cells)
            shade = r"\shadeMM " if label == r"\mm" else ""
            lines.append(f"    {shade}\\quad {label} & {row} & {macro:.1f} \\\\")
        if package == "sat26":
            lines.append(r"    \addlinespace[2pt]")
    header_n = " & ".join(f"{n[c]}" for c, _ in CONTESTS)
    body = "\n".join(lines)
    path = Path(sys.argv[1])
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"(%% BEGIN v8:tab-wave5-contests\n)(.*?)(\s*%% END v8:tab-wave5-contests)", flags=re.S)
    if not pattern.search(text):
        raise SystemExit("markers not found")
    text = pattern.sub(lambda mo: mo.group(1) + body + "\n" + mo.group(3).lstrip(), text)
    path.write_text(text, encoding="utf-8")
    print(body)
    print("problems per contest:", header_n)


if __name__ == "__main__":
    main()
