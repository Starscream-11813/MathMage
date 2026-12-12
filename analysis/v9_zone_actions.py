"""What MathMage-D buys in each stage-0 zone of the fifth wave (descriptive; no API calls, no grading).

For every fifth-wave unit, the frozen stopping rule (stop_index at the team's mu_D) is replayed over the recorded
maximal run; the base actions bought before the revision phase are counted by kind and averaged per unit within each
zone (every member right, some member right, no member right at stage 0). Revisions per unit are in
v9_results.json (zones). Writes results/tables/v9_zone_actions.json, read by analysis/v9_macros.py.

Run: python analysis/run_audited.py analysis/v9_zone_actions.py --package lane
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import v9_results as V9R  # noqa: E402
from mathmage.analysis.frontier import stop_index  # noqa: E402

ZONES = ("all right", "mixed", "all wrong")


def team_actions(V8R, package: str, mu: float) -> dict:
    rows = V8R.wave5_rows(package)
    bought: dict[str, Counter] = defaultdict(Counter)
    ks: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        steps = r.get("anytime") or r["_record"]["meta"]["anytime"]
        k = stop_index(steps, mu)
        zone = V9R.zone_of(r)
        ks[zone].append(k)
        for s in steps[:k]:
            bought[zone][str((s.get("chosen") or {}).get("kind"))] += 1
    out = {"mu_D": mu}
    for zone in ZONES:
        n = len(ks[zone])
        out[zone] = {"n": n, "actions_per_unit": float(np.mean(ks[zone])) if n else None,
                     "share_buying": float(np.mean([k > 0 for k in ks[zone]])) if n else None,
                     "per_unit": {a: c / n for a, c in bought[zone].most_common()} if n else {}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", default=None)          # read by the guard (analysis/run_audited.py)
    parser.parse_args()
    _, V8R = V9R._imports()
    art = json.loads((V9R.RUNS / "program_v8/mathmage_d_artifact.json").read_text(encoding="utf-8"))
    out = {"teams": {p: team_actions(V8R, p, float(art["teams"][p]["mu_D"])) for p in ("sat26", "lane")}}
    path = REPO / "results/tables/v9_zone_actions.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
