"""How many peer revisions MathMage buys on the SAT-style team, and what they did (offline; no API calls).

Reads results/tables/v8_md_units.json (MathMage-D per unit, with the number of revisions bought), the session's
units cache (MathMage without revision, mu*, per unit) and the recorded partial-debate rows (o3-mini fixed; Haiku and
DeepSeek revise once). Writes only beside this script.
"""
from __future__ import annotations
import os

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import netguard  # noqa: E402,F401

REPO = Path(__file__).resolve().parents[2]
CACHE = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MATHMAGE_UNITS_CACHE", "units_cache.pkl"))  # the units cache of analysis/v8_holistic.py --cache
V8 = REPO / "runs/live_20261018/program_v8"


def main():
    md = json.loads((REPO / "results/tables/v8_md_units.json").read_text(encoding="utf-8"))
    with open(CACHE, "rb") as fh:
        sets = pickle.load(fh)
    deb = {}
    for p in sorted((V8 / "main/debate_p_partial/graded").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        deb[(r["item_id"], int(r.get("seed", 0)))] = r
    out = {}
    union = {}
    for key in ("E1", "sat216"):
        mdu = {(u["item_id"], int(u["seed"])): u for u in md[key]}
        mu = {(u["item_id"], int(u.get("seed", 0))): u for u in sets[key]["methods"]["mu*"]}
        assert set(mdu) == set(mu), key
        n = len(mdu)
        revs = sum(u["revisions"] for u in mdu.values())
        with_rev = sum(1 for u in mdu.values() if u["revisions"] > 0)
        dist = Counter(u["revisions"] for u in mdu.values())
        wins = [k for k in mdu if mdu[k]["final_correct"] > float(mu[k]["final_correct"]) + 1e-9]
        losses = [k for k in mdu if mdu[k]["final_correct"] < float(mu[k]["final_correct"]) - 1e-9]
        changed_without_rev = [k for k in wins + losses if mdu[k]["revisions"] == 0]
        # recorded revisions available: Haiku and DeepSeek in the partial debate (o3-mini is a fixed voter)
        avail = Counter()
        rev_right = Counter()
        stage0_right = Counter()
        for k in mdu:
            d = deb[k]
            for s in d["samples"]:
                if s.get("fixed_voter") or s.get("program_voter") or s.get("model_key") == "program":
                    continue
                avail[s["model_key"]] += 1
                rev_right[s["model_key"]] += bool(s.get("correct"))
            for i, ok in enumerate(d.get("stage0_correct") or []):
                stage0_right[i] += bool(ok)
        bench = Counter(u["benchmark"] for u in mdu.values())
        by_bench = {}
        for b in sorted(bench):
            ks = [k for k in mdu if mdu[k]["benchmark"] == b]
            by_bench[b] = {"n": len(ks), "revisions": sum(mdu[k]["revisions"] for k in ks),
                           "wins": sum(1 for k in ks if k in wins), "losses": sum(1 for k in ks if k in losses)}
        out[key] = {"n": n, "revisions_bought": revs, "revisions_per_problem": revs / n,
                    "problems_with_revision": with_rev, "revisions_distribution": dict(sorted(dist.items())),
                    "wins_vs_mu*": len(wins), "losses_vs_mu*": len(losses),
                    "changed_without_revision": len(changed_without_rev),
                    "available_revisions": dict(avail), "available_total": sum(avail.values()),
                    "revision_correct_rate": {m: rev_right[m] / avail[m] for m in avail},
                    "stage0_correct_rate_by_k": {i: stage0_right[i] / n for i in stage0_right},
                    "by_benchmark": by_bench,
                    "loss_items": sorted(k[0] for k in losses), "win_items": sorted(k[0] for k in wins)}
        for k, u in mdu.items():
            if k in union and union[k]["revisions"] != u["revisions"]:
                out.setdefault("shared_mismatch", []).append(k[0])
            union[k] = {"revisions": u["revisions"], "win": k in wins, "loss": k in losses}
    out["union"] = {"n": len(union), "revisions_bought": sum(v["revisions"] for v in union.values()),
                    "problems_with_revision": sum(1 for v in union.values() if v["revisions"] > 0),
                    "wins": sum(v["win"] for v in union.values()), "losses": sum(v["loss"] for v in union.values())}
    # context: the 2026 team's fourth-wave (development) revisions
    for key in ("fresh26", "fresh_open"):
        us = md[key]
        out[key] = {"n_units": len(us), "revisions_bought": sum(u["revisions"] for u in us),
                    "revisions_per_unit": sum(u["revisions"] for u in us) / len(us)}
    (REPO / "results" / "checks").mkdir(parents=True, exist_ok=True)
    (REPO / "results" / "checks" / "sat_revisions.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
