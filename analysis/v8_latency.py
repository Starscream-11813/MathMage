"""Latency on the fifth wave from recorded calls (read-only; no API calls): sequential model calls on each method's
critical path and the wall-clock time those recorded calls imply.

Critical paths:
  stage 0      members and the coder run in parallel; a member's certificate checks follow its solution;
  vote         the slowest member;  SC@5 (2026 team) the slowest of five parallel samples;
  USC / MoA    stage 0 (members and program) then the judge or aggregator;
  debate       stage 0 (members and program) then the slowest member's revision (one parallel round);
  adaptive     debate, or stage 0 alone when stage 0 is unanimous;
  MathMage     stage 0 with checks, then each scaffold bought up to its stop at mu_D (calls of one action in
               sequence), then each revision it buys, counted as sequential single calls (an upper bound: the
               frozen policy may buy several in one parallel round).
MathMage's revisions are replayed with the frozen MathMage-D policy (scripts/v8_mathmage_d.py) at the frozen mu_D;
their latencies are those of the debate runs' recorded round-2 calls, which are the replayed revisions.

    python analysis/v8_latency.py            # writes results/tables/v8_latency.json
"""
import functools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import v6_results as V6R  # noqa: E402,F401  (installs the grading audit: robust equivalence and re-graded rows)

import v8_results as R8  # noqa: E402
import v8_mathmage_d as MD  # noqa: E402
from mathmage.analysis.frontier import stop_index  # noqa: E402
from mathmage.grading.equiv import cluster  # noqa: E402
from mathmage.team.posterior import PosteriorParams  # noqa: E402

V8 = R8.V8


def lat(c):
    return float(c.get("latency_s") or 0.0)


def stage0(rec, with_checks):
    calls = rec["meta"]["calls"][: rec["meta"]["anytime"][0]["calls"]]
    members = {c["role"]: lat(c) for c in calls if c.get("phase") == "stage0"}
    checks = defaultdict(float)
    for c in calls:
        if c.get("phase") == "verify_partial":
            checks[c.get("role")] += lat(c)
    program = max([lat(c) for c in calls if c.get("phase") == "verify_forward"] or [0.0])
    paths = []
    for role, t in members.items():
        idx = role.split("=")[-1]
        paths.append(t + (checks.get(f"s0-{idx}", 0.0) if with_checks else 0.0))
    wall = max(paths + [program])
    depth = 1 + (1 if with_checks and checks else 0)
    return wall, depth, members


def agents(package, job):
    out = {}
    for b in ("b", "c"):
        d = V8 / package / f"v8{b}_{job}"
        for f in sorted((d / "graded").glob("*.json")):
            g = json.loads(f.read_text(encoding="utf-8"))
            a = json.loads((d / "agent" / f.name).read_text(encoding="utf-8"))
            out[(g["item_id"], int(g.get("seed", 0)))] = (g, a)
    return out


def summarize(xs):
    xs = np.asarray(xs, dtype=float)
    return {"mean": float(xs.mean()), "median": float(np.median(xs)), "p90": float(np.percentile(xs, 90)),
            "n": int(len(xs))}


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results/tables/v8_latency.json"
    art = json.loads((V8 / "mathmage_d_artifact.json").read_text(encoding="utf-8"))
    reg = R8.Registry8(V6R.Registry6())
    result = {}
    for package in (sys.argv[2].split(",") if len(sys.argv) > 2 else ("sat26", "lane")):  # optional team list
        rows = R8.wave5_rows(package, ("b", "c"))
        t = art["teams"][package]
        artifact = json.loads((REPO / "runs/live_20261018" / R8.WAVE5_STUDY[package][2]).read_text(encoding="utf-8"))
        params = PosteriorParams.from_dict(artifact["posterior_params"])
        rp = MD.RevisionParams(**t["revision"])
        deb, usc, moa = agents(package, "debate_p"), agents(package, "usc_p"), agents(package, "moa_p")
        sc = agents(package, "sc_best") if package == "sat26" else {}
        acc = defaultdict(lambda: {"wall": [], "depth": []})
        for row in rows:
            key = (row["item_id"], int(row.get("seed", 0)))
            if key not in deb:
                continue
            rec = row["_record"]
            fmt = reg[row["item_id"]].answer_format
            s0_mm, d0_mm, members = stage0(rec, with_checks=True)
            s0_plain, _, _ = stage0(rec, with_checks=False)
            vote_wall = max(members.values())
            acc["majority vote"]["wall"].append(vote_wall)
            acc["majority vote"]["depth"].append(1)
            # MathMage at mu_D: scaffold phase up to the stop, then the replayed revisions
            steps = rec.get("_graded_anytime") or rec["meta"]["anytime"]
            k = stop_index(steps, float(t["mu_D"]))
            logged = rec["meta"]["anytime"]
            calls = rec["meta"]["calls"]
            wall, depth = s0_mm, d0_mm
            for j in range(k):
                seg = calls[logged[j]["calls"]: logged[j + 1]["calls"]]
                wall += sum(lat(c) for c in seg)
                depth += len(seg)
            g_deb, a_deb = deb[key]
            revisions = R8._revisions(g_deb)
            r = MD.mathmage_d(rec, params, rp, float(t["mu_D"]), fmt, revisions, t["cost_estimate_usd"],
                              t["epsilon"], mode=t["mode"])
            if r["k"] != k:
                raise ValueError(f"{key}: stop index {r['k']} != {k}")
            r2 = {int(c["k"]): lat(c) for c in a_deb["calls"]}
            wall += sum(r2.get(i, 0.0) for i in r["bought"])
            depth += len(r["bought"])
            acc["MathMage"]["wall"].append(wall)
            acc["MathMage"]["depth"].append(depth)
            # baselines shown the program
            round2 = max(r2.values()) if r2 else 0.0
            acc["debate + program"]["wall"].append(s0_plain + round2)
            acc["debate + program"]["depth"].append(2)
            pool = [c for c in row["_candidates"] if c["id"] in ("s0-0", "s0-1", "s0-2", "s0-tool")
                    and c.get("valid", True) and c.get("answer") is not None]
            mem = [c for c in pool if c["id"] != "s0-tool"]
            labels = cluster([c["answer"] for c in pool], fmt) if pool else []
            unanimous = len(mem) == 3 and len(set(labels)) == 1
            acc["adaptive debate + program"]["wall"].append(s0_plain if unanimous else s0_plain + round2)
            acc["adaptive debate + program"]["depth"].append(1 if unanimous else 2)
            for name, src in (("USC + program", usc), ("MoA + program", moa)):
                if key in src:
                    acc[name]["wall"].append(s0_plain + sum(lat(c) for c in src[key][1]["calls"]))
                    acc[name]["depth"].append(2)
            if key in sc:
                samples = [lat(c) for c in sc[key][1]["calls"] if not c.get("reused_stage0")]
                first = members.get("member=0", 0.0)
                acc["SC@5 (GPT-5-mini)"]["wall"].append(max(samples + [first]))
                acc["SC@5 (GPT-5-mini)"]["depth"].append(1)
        result[package] = {m: {"wall_s": summarize(v["wall"]), "sequential_calls": summarize(v["depth"])}
                           for m, v in acc.items()}
        for m, v in result[package].items():
            print(f"{package:6s} {m:28s} calls {v['sequential_calls']['mean']:.2f} (max p90 {v['sequential_calls']['p90']:.0f})"
                  f"  wall median {v['wall_s']['median']:.0f}s mean {v['wall_s']['mean']:.0f}s p90 {v['wall_s']['p90']:.0f}s",
                  flush=True)
    out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
