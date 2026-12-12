"""How often the grading audit's infinity rule changes what the frozen exact_correct returns (read-only; no API calls).

The frozen numeric check accepts an infinite answer as equal to any finite one (|x - y| = inf <= 1e-12 * inf);
analysis/grading_audit.robust_exact_correct treats a pair in which exactly one answer names infinity as not equivalent.
This script finds every recorded answer of the guarded-era runs that names infinity, pairs it with its item's gold
answer and with every other answer recorded beside it, and asks the frozen exact_correct (unguarded, one comparison at
a time, 60 s deadline) for each pair in both directions. It prints the pairs on which the rule and the frozen function
disagree. Writes runs/live_20261018/grading_audit/infinity.json.

    python analysis/grading_audit_infinity.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grading_audit as GA  # noqa: E402


def main():
    guard = GA._standalone_guard()
    eq = guard.EQ
    vaults = GA.Vaults()
    pools = defaultdict(set)                       # item -> every answer recorded for it
    for f in GA.graded_files(GA.PROGRAMS):
        row = json.loads(f.read_text(encoding="utf-8"))
        item = row.get("item_id")
        answers = [g.get("extracted") for g in (row.get("candidate_grades") or {}).values()]
        answers += [s.get("answer") for s in row.get("samples") or []]
        answers += [row.get(k) for k in ("program_answer", "usc_answer", "moa_answer")]
        pools[item].update(a for a in answers if isinstance(a, str) and a)
    child = guard.GradingChild()
    child.SPARES = 1
    report = []
    for item, answers in sorted(pools.items()):
        inf = sorted(a for a in answers if GA._names_infinity(eq.clean_answer(a)))
        if not inf:
            continue
        partners = sorted((answers - set(inf)) | {vaults.gold[item]})
        for a in inf:
            for b in partners:
                if GA._names_infinity(eq.clean_answer(b)):
                    continue
                for g, p in ((b, a), (a, b)):
                    result, status = child.request({"g": g, "p": p}, GA.DEADLINE_S)
                    if status == "ok" and result:
                        report.append({"item_id": item, "gold_side": g, "pred_side": p,
                                       "gold_answer": vaults.gold[item]})
                        print(f"  frozen True, rule False: {item}: {g!r} vs {p!r}", flush=True)
    child.shutdown()
    (GA.AUDIT / "infinity.json").write_text(json.dumps({"disagreements": report}, indent=1, ensure_ascii=False),
                                            encoding="utf-8")
    print(f"{len(report)} ordered pairs on which the infinity rule overrides the frozen function")


if __name__ == "__main__":
    main()
