"""An unsupervised Dawid-Skene baseline at stage 0 (read-only; no API calls).

    python analysis/v8_dawid_skene.py --cache <units_cache.pkl> [--samples 2000] [--M 100]

One-coin Dawid-Skene for open-ended answers, fitted by EM on each evaluation set's own stage-0 answers, with no labels
(transductive): every author a (a member model, or the program) is right with probability p_a; a wrong answer falls on
any particular other answer with probability (1 - p_a)/(M - 1), as in Proposition 2; the truth is one of the observed
clusters or none of them (prior pi_0, also fitted). The decision is the cluster with the largest posterior. Identical
members (the open-weight team's three gpt-oss instances) share one p. This answers "can a team learn whom to trust from
its test answers alone?", the label-free counterpart of the 16-problem calibration.

Writes results/tables/v8_dawid_skene.{json,md}: accuracy, fitted p_a, and paired contrasts with the stage-0 posterior,
the log-odds vote with training accuracies, MathMage without revision at mu* and MathMage (with revision).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "analysis", REPO / "scripts"):
    sys.path.insert(0, str(p))
T = REPO / "results/tables"


def fit_ds(pools, M, iters=200, tol=1e-9):
    authors = sorted({a for pl in pools for a in pl["authors"]})
    p = {a: 0.6 for a in authors}
    pi0 = 0.2
    post = []
    for _ in range(iters):
        post, num, den, none = [], defaultdict(float), defaultdict(float), 0.0
        for pl in pools:
            labs = sorted(set(pl["labels"]))
            if not labs:
                post.append({})
                continue
            logw = {}
            for c in labs + [None]:
                lw = math.log(pi0) if c is None else math.log((1 - pi0) / len(labs))
                for a, lab in zip(pl["authors"], pl["labels"]):
                    lw += math.log(p[a]) if lab == c else math.log((1 - p[a]) / (M - 1))
                logw[c] = lw
            mx = max(logw.values())
            z = sum(math.exp(v - mx) for v in logw.values())
            q = {c: math.exp(v - mx) / z for c, v in logw.items()}
            post.append(q)
            none += q[None]
            for a, lab in zip(pl["authors"], pl["labels"]):
                num[a] += q[lab]
                den[a] += 1.0
        new = {a: min(max(num[a] / den[a], 1e-4), 1 - 1e-4) if den[a] else p[a] for a in authors}
        new_pi0 = min(max(none / max(1, sum(1 for pl in pools if pl["labels"])), 1e-4), 1 - 1e-4)
        delta = max(abs(new[a] - p[a]) for a in authors) + abs(new_pi0 - pi0)
        p, pi0 = new, new_pi0
        if delta < tol:
            break
    picks = []
    for pl, q in zip(pools, post):
        if not q:
            picks.append(False)
            continue
        labs = [c for c in q if c is not None]
        top = max(labs, key=lambda c: (q[c], -pl["labels"].index(c)))
        picks.append(any(ok for ok, lab in zip(pl["correct"], pl["labels"]) if lab == top))
    return picks, p, pi0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--M", type=int, default=100)
    args = ap.parse_args()
    import v8_noncall as NC
    import v6_results as V6R
    V4R = V6R.V4R
    reg = V6R.Registry6()
    sets = NC.load(args.cache)
    mds = json.loads((T / "v8_md_units.json").read_text(encoding="utf-8")) if (T / "v8_md_units.json").exists() else {}
    out = {"M": args.M, "sets": {}}
    lines = ["# Unsupervised Dawid-Skene at stage 0 (analysis/v8_dawid_skene.py; no labels, fitted on each set's answers)", ""]
    for key in ("E1", "sat216", "fresh26", "E2", "open1968", "fresh_open"):
        rows = sets[key]["rows"]
        pools = NC.stage0_pools(rows, reg)
        picks, p, pi0 = fit_ds(pools, args.M)
        units = [NC.R.base(r, float(ok), pl["cost"]) for r, pl, ok in zip(rows, pools, picks)]
        methods = sets[key]["methods"]
        refs = {"stage-0 posterior": methods.get("posterior"), "vote + program": methods.get("vote + program"),
                "mu*": methods.get("mu*")}
        if mds.get(key):
            refs["MathMage-D"] = mds[key]
        block = {"fitted_p": p, "pi0": pi0, "summary": V6R.summarize(units, args.samples),
                 "contrasts": {f"{n} vs Dawid-Skene": V4R.contrast(v, units, args.samples) for n, v in refs.items() if v}}
        out["sets"][key] = block
        s = block["summary"]
        lines += [f"## {key}: Dawid-Skene {100 * s['macro']:.1f} (SE {100 * s['sd']:.1f}); pi0 {pi0:.3f}; fitted p: "
                  + ", ".join(f"{a} {v:.3f}" for a, v in p.items()), ""]
        for n, c in block["contrasts"].items():
            lines.append(f"- {n}: {100 * c['estimate']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}] "
                         f"(p={c['p']:.3f}; n={c['n']})")
        lines.append("")
        print(lines[-len(block["contrasts"]) - 3], flush=True)

    def js(x):
        if isinstance(x, dict):
            return {str(k): js(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [js(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    (T / "v8_dawid_skene.json").write_text(json.dumps(js(out), indent=1), encoding="utf-8")
    (T / "v8_dawid_skene.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
