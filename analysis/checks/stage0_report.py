"""Summaries of stage0_units.pkl (read-only)."""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "checks"
U = pickle.loads((OUT / "stage0_units.pkl").read_bytes())


def macro(units, f):
    by = defaultdict(list)
    for u in units:
        by[u["benchmark"]].append(float(f(u)))
    return float(np.mean([np.mean(v) for v in by.values()]))


rep = {}
print("== conventions: logged posterior correctness vs reconstructed (cluster / representative) ==")
for key, units in U.items():
    full = [u["variants"]["posterior (full)"] for u in units]
    n_cl = sum(u["logged"]["correct"] != f["cluster"] for u, f in zip(units, full))
    n_rp = sum(u["logged"]["correct"] != f["rep"] for u, f in zip(units, full))
    wv_cl_rp = sum(u["variants"]["weighted vote + program"]["cluster"] != u["variants"]["weighted vote + program"]["rep"]
                   for u in units)
    print(f"{key:12s} n={len(units):5d}  logged!=cluster-graded {n_cl}  logged!=rep-graded {n_rp}  "
          f"WV cluster!=rep {wv_cl_rp}  | macro: logged {100 * macro(units, lambda u: u['logged']['correct']):.2f} "
          f"rec-cluster {100 * macro(units, lambda u: u['variants']['posterior (full)']['cluster']):.2f} "
          f"rec-rep {100 * macro(units, lambda u: u['variants']['posterior (full)']['rep']):.2f} | WV cluster "
          f"{100 * macro(units, lambda u: u['variants']['weighted vote + program']['cluster']):.2f} rep "
          f"{100 * macro(units, lambda u: u['variants']['weighted vote + program']['rep']):.2f}")
    for u, f in zip(units, full):
        if u["logged"]["correct"] != f["rep"] or u["logged"]["top"] != f["top"]:
            print("    differs:", u["item_id"], u["seed"], "logged", u["logged"], "rec", f)

print()
print("== where the posterior's extra terms change the stage-0 decision (posterior = logged pick and grade) ==")
for key, units in U.items():
    d = [u for u in units if u["logged"]["top"] != u["variants"]["weighted vote + program"]["top"]]
    post_ok = [u["logged"]["correct"] for u in d]
    wv_cl = [u["variants"]["weighted vote + program"]["cluster"] for u in d]
    wv_rp = [u["variants"]["weighted vote + program"]["rep"] for u in d]
    pw = sum(p and not w for p, w in zip(post_ok, wv_rp))
    wp = sum(w and not p for p, w in zip(post_ok, wv_rp))
    probs = len({u["item_id"] for u in d})
    rep[key] = {"units": len(units), "problems": len({u["item_id"] for u in units}), "differ_units": len(d),
                "differ_problems": probs, "post_right": int(sum(post_ok)), "wv_right_rep": int(sum(wv_rp)),
                "wv_right_cluster": int(sum(wv_cl)), "post_only": pw, "wv_only": wp,
                "macro_post_logged": macro(units, lambda u: u["logged"]["correct"]),
                "macro_wv_cluster": macro(units, lambda u: u["variants"]["weighted vote + program"]["cluster"]),
                "macro_wv_rep": macro(units, lambda u: u["variants"]["weighted vote + program"]["rep"])}
    print(f"{key:12s} differ {len(d):4d}/{len(units):5d} units ({100 * len(d) / len(units):.1f}%), {probs} problems; "
          f"on them posterior right {sum(post_ok)}, WV right {sum(wv_rp)} (cluster-graded {sum(wv_cl)}); "
          f"posterior-only {pw}, WV-only {wp}")
(OUT / "stage0_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")

print()
print("== E1 Table 36 under both conventions ==")
units = U["E1"]
names = ["posterior (full)", "posterior, no program answer", "posterior, no check evidence", "posterior, equal abilities",
         "posterior, difficulty fixed", "vote + program", "vote + program as tie-breaker", "weighted vote + program"]
for n in names:
    c = macro(units, lambda u: u["variants"][n]["cluster"])
    r = macro(units, lambda u: u["variants"][n]["rep"])
    print(f"  {n:34s} cluster {100 * c:.2f}   rep {100 * r:.2f}")
print("  members' majority vote (logged initial vote) is graded on the vote's own answer")
