"""Accuracy and cost of every baseline relative to MathMage (with revision), on every evaluation set (read-only).

    python analysis/v8_frontier.py [--draft] [--copy-to <folder>]

Sets: the six of the first four waves (results/tables/v8_md_sets.json: held-out replays and cross-fitted
development) and, when present, the fifth wave (results/tables/v8_results.json). Baselines are the strongest version
of each family: majority vote, the strongest available self-consistency, and USC, MoA and debate shown MathMage's
program. Writes results/tables/v8_frontier.json and results/figures/v8/frontier_v8.pdf (house style).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["MATHMAGE_PALETTE"] = "paper"            # the paper's nine colours; must precede the style import
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
T = REPO / "results/tables"
OUT_FIG = REPO / "results/figures/v8"

SIX = {"E1": "SAT-style", "sat216": "SAT-style", "fresh26": "2026", "E2": "open", "open1968": "open",
       "fresh_open": "open"}
SC = {"E1": "SC", "sat216": "SC", "fresh26": "SC@5 (GPT-5-mini)", "E2": None, "open1968": "SC",
      "fresh_open": "SC@5 (pooled seeds)"}
FAMILY = {"vote": "vote", "SC": "SC", "USC + program": "USC", "MoA + program": "MoA", "debate + program": "debate"}


def pairs():
    md = json.loads((T / "v8_md_sets.json").read_text(encoding="utf-8"))["sets"]
    rows = []
    for key, team in SIX.items():
        b = md[key]
        ref = b["methods"]["MathMage-D"]
        for name, fam in FAMILY.items():
            src = SC[key] if name == "SC" else name
            if not src or src not in b["methods"]:
                continue
            m, c = b["methods"][src], b["contrasts"].get(f"MathMage-D vs {src}") or {}
            rows.append({"set": key, "team": team, "wave": "earlier", "method": name, "family": fam,
                         "acc": m["macro"], "cost": m["cost"], "mm_acc": ref["macro"], "mm_cost": ref["cost"],
                         "delta": 100 * (m["macro"] - ref["macro"]), "ratio": m["cost"] / ref["cost"],
                         "significant": bool(c) and (c["low"] > 0 or c["high"] < 0)})
    res = json.loads((T / "v8_results.json").read_text(encoding="utf-8"))
    w5 = (res.get("wave5") or res.get("wave5_bc") or res.get("wave5_b")
          if (REPO / "runs/live_20261018/program_v8/plan_v8c.json").exists() else None)   # blinding
    if w5:
        for package, b in w5["teams"].items():
            team = "2026" if package == "sat26" else "open"
            ref = b["methods"]["MathMage-D"]
            sc = "SC@5 (GPT-5-mini)" if package == "sat26" else "SC@5 (pooled seeds)"
            for name, fam in FAMILY.items():
                src = sc if name == "SC" else name
                m = b["methods"].get(src)
                if not m:
                    continue
                c = b["primary"].get(f"MathMage-D vs {src}") or {}
                rows.append({"set": f"wave5:{package}", "team": team, "wave": "fifth", "method": name, "family": fam,
                             "acc": m["macro"], "cost": m["cost"], "mm_acc": ref["macro"], "mm_cost": ref["cost"],
                             "delta": 100 * (m["macro"] - ref["macro"]), "ratio": m["cost"] / ref["cost"],
                             "significant": bool(c) and c.get("holm_p", 1.0) < 0.05})
    return rows


def summary(rows):
    above = [r for r in rows if r["delta"] > 0]
    deb = [r for r in rows if r["method"] == "debate + program"]
    return {"pairs": len(rows), "below": sum(r["delta"] < 0 for r in rows),
            "below_costlier": sum(r["delta"] < 0 and r["ratio"] > 1 for r in rows),
            "above": len(above), "above_cheaper": sum(r["ratio"] < 1 for r in above),
            "above_significant": sum(r["significant"] for r in above),
            "below_significant": sum(r["significant"] for r in rows if r["delta"] < 0),
            "debate_ratio": [min(r["ratio"] for r in deb), max(r["ratio"] for r in deb)] if deb else None,
            "debate_delta": [min(r["delta"] for r in deb), max(r["delta"] for r in deb)] if deb else None}


def figure(rows, s, draft):
    from mathmage.analysis import style
    style.use(publication=not draft, base_size=7.6)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    P = style.P
    colour = {"vote": P["lav1"], "SC": P["cyan"], "USC": P["indigo"], "MoA": P["violet"], "debate": P["pink"]}
    names = {"vote": "majority vote", "SC": "self-consistency", "USC": "USC + program", "MoA": "MoA + program",
             "debate": "debate + program"}
    marker = {"SAT-style": "o", "2026": "s", "open": "^"}
    size = {"o": 4.6, "s": 4.4, "^": 5.0}
    fig, ax = plt.subplots(figsize=(3.03, 2.5))
    xs = [r["ratio"] for r in rows]
    ys = [r["delta"] for r in rows]
    x0, x1 = min(0.6, min(xs) * 0.92), max(1.7, max(xs) * 1.08)
    y0, y1 = min(ys) - 2.0, max(4.0, max(ys) + 2.0)
    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.fill_between([x0, 1], 0, y1, color=style.tint(P["pink"], 0.86), lw=0, zorder=0)
    ax.fill_between([1, x1], y0, 0, color=style.tint(P["lav1"], 0.84), lw=0, zorder=0)
    ax.axhline(0, color=P["lav2"], lw=0.6, zorder=1)
    ax.axvline(1, color=P["lav2"], lw=0.6, zorder=1)
    for r in rows:
        mk, c = marker[r["team"]], colour[r["family"]]
        fifth = r["wave"] == "fifth"
        ax.plot(r["ratio"], r["delta"], mk, ms=size[mk] + (0.8 if fifth else 0), mfc=c if fifth else "white", mec=c,
                mew=0.9, zorder=4 if fifth else 3)
    ax.plot(1, 0, "*", ms=10, color=P["purple"], mec="white", mew=0.5, zorder=5)
    corner = dict(fontsize=6.3, style="italic", color=P["lav4"], linespacing=1.15)
    ax.text(x0 * 1.02, y1 - 0.6, f"more accurate\nand cheaper: {s['above_cheaper']}", ha="left", va="top", **corner)
    ax.text(x1 / 1.02, y0 + 0.5, f"less accurate and costlier: {s['below_costlier']}", ha="right", va="bottom", **corner)
    ticks = [t for t in (0.5, 0.7, 1.0, 1.5, 2.0, 3.0) if x0 <= t <= x1]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f"{v:g}$\\times$"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f"${v:+.0f}$" if v else "0"))
    ax.set_xlabel("cost per problem relative to MathMage (log scale)")
    ax.set_ylabel("$\\Delta$ accuracy (points)", labelpad=1)
    ax.grid(alpha=.35)
    handles = [Line2D([], [], ls="none", marker="o", ms=4.2, color=colour[f], label=names[f]) for f in colour]
    handles.append(Line2D([], [], ls="none", marker="*", ms=7.5, color=P["purple"], mec="white", mew=0.4,
                          label="MathMage"))
    handles += [Line2D([], [], ls="none", marker=m, ms=size[m], mfc="white", mec=P["muted"], mew=0.8, label=lab)
                for m, lab in (("o", "SAT-style team"), ("s", "2026 team"), ("^", "open-weight team"))]
    handles.append(Line2D([], [], ls="none", marker="s", ms=4.4, mfc=P["muted"], mec=P["muted"], label="fifth wave"))
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.43, -0.21), ncol=3, fontsize=6.3,
                    frameon=False, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.0, handlelength=1.0,
                    labelspacing=0.3)
    for t in leg.get_texts():
        t.set_color(P["ink"])
    fig.tight_layout(pad=0.25)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    out = style.save(fig, "frontier_v8", OUT_FIG)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--copy-to")
    args = ap.parse_args()
    rows = pairs()
    s = summary(rows)
    (T / "v8_frontier.json").write_text(json.dumps({"pairs": rows, "summary": s}, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    out = figure(rows, s, args.draft)
    print(out)
    if args.copy_to:
        shutil.copy(out[0], Path(args.copy_to) / "frontier_v8.pdf")


if __name__ == "__main__":
    main()
