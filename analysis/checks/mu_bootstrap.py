"""(c) Stability of the knee rule that froze mu* (read-only; no API calls).

Reproduces each team's frozen mu* from its ten recorded development maximal runs with the frozen code
(mathmage.analysis.frontier + the knee rule of mathmage/experiments/offline.py, lines 527-533), then bootstraps the ten
development families (one seed each) and records which price the rule picks in each draw.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from mathmage.analysis.frontier import frontier, operating_point  # noqa: E402

OUT = REPO / "results" / "checks"
TEAMS = {"sat": REPO / "runs/live_20261018/program_v3/offline_sat",
         "open": REPO / "runs/live_20261018/program_open/offline_open",
         "sat26": REPO / "runs/live_20261018/program_v6/offline_sat26"}


def knee(items):
    """The frozen rule: the cheapest threshold within one point of the best development accuracy."""
    fr = frontier(items)
    top = max(p["accuracy"] for p in fr)
    k = min((p for p in fr if p["accuracy"] >= top - 0.01), key=lambda p: p["cost_usd"])
    return float(k["mu"]), k, fr


def main(B=20000, seed=0):
    out = {}
    for team, root in TEAMS.items():
        art = json.loads((root / "artifacts.json").read_text(encoding="utf-8"))
        rows = json.loads((root / "development_evidence.json").read_text(encoding="utf-8"))["policy_rows"]
        mu, k, fr = knee(rows)
        frozen = float(art["mu_star"])
        # per-item trajectory summary: which step flips correctness, and at which ratio
        traj = []
        for r in rows:
            steps = r["anytime"]
            traj.append({"item": r["item_id"], "benchmark": r["benchmark"],
                         "correct_by_step": [bool(s["correct"]) for s in steps],
                         "ratios": [round(float(s["chosen"]["ratio"]), 4) if s.get("chosen") else None for s in steps],
                         "cost_by_step": [round(float(s["cost_usd"]), 5) for s in steps]})
        rng = np.random.default_rng(seed)
        picks, picks_strat = Counter(), Counter()
        bench = {}
        for i, r in enumerate(rows):
            bench.setdefault(r["benchmark"], []).append(i)
        for _ in range(B):
            idx = rng.integers(0, len(rows), len(rows))
            picks[round(knee([rows[i] for i in idx])[0], 6)] += 1
            idx2 = [b[j] for b in bench.values() for j in rng.integers(0, len(b), len(b))]
            picks_strat[round(knee([rows[i] for i in idx2])[0], 6)] += 1
        out[team] = {"frozen_mu_star": frozen, "reproduced": mu, "reproduces": abs(mu - frozen) < 1e-9,
                     "frozen_point": k, "frontier": fr, "trajectories": traj, "B": B,
                     "bootstrap_picks": {str(m): c for m, c in sorted(picks.items())},
                     "bootstrap_picks_stratified": {str(m): c for m, c in sorted(picks_strat.items())}}
        print(team, "frozen", frozen, "reproduced", mu, "ok" if abs(mu - frozen) < 1e-9 else "MISMATCH")
        print("  share picking the frozen price:", picks[round(frozen, 6)] / B, "stratified:",
              picks_strat[round(frozen, 6)] / B)
        for m, c in sorted(picks.items(), key=lambda t: -t[1])[:8]:
            print(f"   mu={m:<12g} {c / B:.3f}   (stratified {picks_strat.get(m, 0) / B:.3f})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mu_bootstrap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
