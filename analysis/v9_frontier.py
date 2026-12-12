"""Accuracy and cost of every baseline relative to MathMage (with revision), on every evaluation set (read-only).
v9: analysis/v8_frontier.py plus the third follow-up's nine published methods on the fifth wave (v9_results.json).

    python analysis/v9_frontier.py [--draft] [--copy-to <folder>]

Sets: the six of the first four waves (results/tables/v8_md_sets.json: held-out replays and cross-fitted
development) and, when present, the fifth wave (results/tables/v8_results.json). Baselines are the strongest version
of each family: majority vote, the strongest available self-consistency, and USC, MoA and debate shown MathMage's
program. Writes results/tables/v9_frontier.json and results/figures/v8/frontier_v9.pdf (house style, one column:
one marker shape, colour = method family, filled = fifth wave; an info box on the pairs more accurate than MathMage;
the build prints any label that touches a point, another label or the page edge).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

os.environ["MATHMAGE_PALETTE"] = "paper"            # the author's nine colours; must precede the style import
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
T = REPO / "results/tables"
OUT_FIG = REPO / "results/figures/v8"

SIX = {"E1": "SAT-style", "sat216": "SAT-style", "fresh26": "2026", "E2": "open", "open1968": "open",
       "fresh_open": "open"}
SC = {"E1": "SC", "sat216": "SC", "fresh26": "SC@5 (GPT-5-mini)", "E2": None, "open1968": "SC",
      "fresh_open": "SC@5 (pooled seeds)"}
FAMILY = {"vote": "vote", "SC": "SC", "USC + program": "USC", "MoA + program": "MoA", "debate + program": "debate"}
V9_FAMILY = {"CISC": "SC", "PoT self-consistency": "SC", "Self-MoA": "MoA", "ReConcile + program": "debate",
             "Debate + program, 2 rounds": "debate", "Debate + program, 3 rounds": "debate", "Self-Refine": "refine",
             "Dynamic Cheatsheet": "refine", "Xolver + program": "refine"}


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
                             "significant": bool(c) and (c["low"] > 0 or c["high"] < 0)})
    v9 = json.loads((T / "v9_results.json").read_text(encoding="utf-8")) if (T / "v9_results.json").exists() else {}
    for package, b in (v9.get("teams") or {}).items():
        team = "2026" if package == "sat26" else "open"
        ref = b["methods"]["MathMage-D"]
        for name, fam in V9_FAMILY.items():
            m = b["methods"].get(name)
            if not m:
                continue
            c = b["L"].get(f"MathMage-D vs {name}") or {}
            rows.append({"set": f"wave5:{package}", "team": team, "wave": "fifth", "method": name, "family": fam,
                         "acc": m["macro"], "cost": m["cost"], "mm_acc": ref["macro"], "mm_cost": ref["cost"],
                         "delta": 100 * (m["macro"] - ref["macro"]), "ratio": m["cost"] / ref["cost"],
                         "significant": bool(c) and (c["low"] > 0 or c["high"] < 0), "v9": True})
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


def box_lines(rows, s):
    """The info box: the pairs more accurate than MathMage, every number computed from the rows."""
    above = [r for r in rows if r["delta"] > 0]
    if not above:
        return []
    sig = sum(r["significant"] for r in above)
    lo, hi = min(r["ratio"] for r in above), max(r["ratio"] for r in above)
    cheaper = s["above_cheaper"]
    d_lo, d_hi = min(r["delta"] for r in above), max(r["delta"] for r in above)
    return [f"{len(above)} of {len(rows)} edge MathMage,",
            f"by {d_lo:.1f}--{d_hi:.1f} points",
            f"({sig or 'none'} significantly),",
            ("but at " if not cheaper else "at ") + f"{lo:.1f}--{hi:.1f}$\\times$ the cost"
            + (f" ({cheaper} cheaper)" if cheaper else "")]


def clashes(fig, ax, rows, texts, radius_pt, star_pt):
    """Every text that touches a point, another text or the figure edge (display units, markers padded)."""
    fig.draw_without_rendering()
    boxes = {}
    for name, t in texts.items():
        patch = t.get_bbox_patch() if hasattr(t, "get_bbox_patch") else None
        boxes[name] = (patch or t).get_window_extent()
    marks = [(r["ratio"], r["delta"], radius_pt, f"{r['method']} ({r['set']})") for r in rows]
    marks.append((1.0, 0.0, star_pt, "the MathMage star"))
    out = []
    for name, bb in boxes.items():
        for x, y, rad, what in marks:
            px, py = ax.transData.transform((x, y))
            dx, dy = max(bb.x0 - px, 0, px - bb.x1), max(bb.y0 - py, 0, py - bb.y1)
            if math.hypot(dx, dy) < rad / 72 * fig.dpi:
                out.append(f"{name} touches {what}")
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > fig.bbox.x1 or bb.y1 > fig.bbox.y1:
            out.append(f"{name} is clipped by the figure edge")
    names = list(boxes)
    out += [f"{a} overlaps {b}" for i, a in enumerate(names) for b in names[i + 1:] if boxes[a].overlaps(boxes[b])]
    tight = ax.get_tightbbox()
    if tight.x0 < 0 or tight.y0 < 0 or tight.x1 > fig.bbox.x1 or tight.y1 > fig.bbox.y1:
        out.append("axis labels are clipped by the figure edge")
    return out


def figure(rows, s, draft):
    from mathmage.analysis import style
    style.use(publication=not draft, base_size=7.6)
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    from matplotlib.transforms import blended_transform_factory
    P = style.P
    mpl.rcParams["savefig.bbox"] = "standard"     # the page is exactly the figure, set at \columnwidth unscaled
    colour = {"vote": P["lav1"], "SC": P["cyan"], "USC": P["indigo"], "MoA": P["violet"], "debate": P["pink"],
              "refine": P["lav4"]}
    names = {"vote": "majority vote", "SC": "SC, CISC, PoT-SC", "USC": "USC + program", "MoA": "MoA, Self-MoA",
             "debate": "debate, ReConcile", "refine": "Self-Refine, DC, Xolver"}
    ms_early, ms_fifth, ms_star = 3.0, 3.4, 8.0     # one shape for every team: colour = family, fill = wave
    W, H = 3.03, 2.85
    left, bottom, right, top = 0.40, 0.33, 0.03, 0.05   # inches
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((left / W, bottom / H, (W - left - right) / W, (H - bottom - top) / H))
    h_ax = H - bottom - top
    xs, ys = [r["ratio"] for r in rows], [r["delta"] for r in rows]
    x0, x1 = min(xs) / 1.1, max(xs) * 1.1
    y0 = min(ys) - 2.0
    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, max(ys) + 2.0)
    # Info box at the top of the more-accurate-but-costlier quadrant; the y range grows until it clears every point.
    lines = box_lines(rows, s)
    texts = {}
    if lines:
        texts["box"] = ax.text(x1 / 1.035, 0.985, "\n".join(lines), transform=blended_transform_factory(
            ax.transData, ax.transAxes), ha="right", va="top", multialignment="left", fontsize=5.4,
            color=P["purple"], linespacing=1.18, zorder=7,
            bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.25", fc=style.tint(P["lav1"], 0.885), ec=P["lav1"], lw=0.5))
        fig.draw_without_rendering()
        bb = texts["box"].get_bbox_patch().get_window_extent()
        h_box = bb.height / fig.dpi + 0.015 * h_ax
        bx0 = ax.transData.inverted().transform((bb.x0, bb.y0))[0]
        under = [r["delta"] for r in rows if r["ratio"] >= bx0 / 1.06] or [0.0]
        clear = (ms_fifth / 2 + 2.5) / 72                   # marker radius and a gap, in inches
        y1 = y0 + (max(under) - y0) / (1 - (h_box + clear) / h_ax)
    else:
        y1 = max(ys) + 2.0
    ax.set_ylim(y0, y1)
    ax.fill_between([x0, 1], 0, y1, color=style.tint(P["pink"], 0.86), lw=0, zorder=0)
    ax.fill_between([1, x1], y0, 0, color=style.tint(P["lav1"], 0.84), lw=0, zorder=0)
    ax.axhline(0, color=P["lav2"], lw=0.6, zorder=1)
    ax.axvline(1, color=P["lav2"], lw=0.6, zorder=1)
    for r in rows:
        c, fifth = colour[r["family"]], r["wave"] == "fifth"
        ax.plot(r["ratio"], r["delta"], "o", ms=ms_fifth if fifth else ms_early, mfc=c if fifth else "white",
                mec="white" if fifth else c, mew=0.3 if fifth else 0.65, zorder=4 if fifth else 3)
    ax.plot(1, 0, "*", ms=ms_star, color=P["purple"], mec="white", mew=0.5, zorder=6)
    texts["star"] = ax.annotate("MathMage", (1, 0), xytext=(-3.5, 3.0), textcoords="offset points", ha="right",
                                va="bottom", fontsize=6.0, color=P["purple"], zorder=6)
    corner = dict(fontsize=5.6, style="italic", color=P["lav4"], linespacing=1.12, zorder=2)
    inset = 0.012 * (y1 - y0)
    texts["corner_ul"] = ax.text(x0 * 1.04, y1 - inset, f"more accurate\nand cheaper: {s['above_cheaper']}",
                                 ha="left", va="top", **corner)
    texts["corner_lr"] = ax.text(x1 / 1.035, y0 + inset, f"less accurate\nand costlier: {s['below_costlier']}",
                                 ha="right", va="bottom", **corner)
    # Legend in two columns either side of MathMage's cost, in the widest empty band below the dense cluster.
    def dot(c, fill=True):
        return dict(ls="none", marker="o", ms=3.6, mfc=c if fill else "white", mec=c, mew=0.65 if not fill else 0)
    cols = (["vote", "SC", "refine"], ["USC", "MoA", "debate"])
    waves = (("first four waves", False), ("fifth wave", True))
    kw = dict(fontsize=5.6, frameon=False, handletextpad=0.35, borderaxespad=0.0, borderpad=0.0, handlelength=0.8,
              labelspacing=0.34)
    side = (1 / 1.06, 1.06)                         # each column about 0.05 in clear of the 1x line
    legs = []
    for i, fams in enumerate(cols):
        handles = [Line2D([], [], label=names[f], **dot(colour[f])) for f in fams]
        handles.append(Line2D([], [], label=waves[i][0], **dot(P["muted"], waves[i][1])))
        leg = Legend(ax, handles, [h.get_label() for h in handles], loc="upper right" if i == 0 else "upper left",
                     bbox_to_anchor=(side[i], y0), bbox_transform=ax.transData, **kw)
        for t in leg.get_texts():
            t.set_color(P["muted"])
        legs.append(leg)
        ax.add_artist(leg)
        texts[f"legend_{i}"] = leg
    # It is centred in the widest vertical gap between the points it spans.
    fig.draw_without_rendering()
    inv = ax.transData.inverted()
    ext = [leg.get_window_extent() for leg in legs]
    lx0, lx1 = inv.transform((ext[0].x0, 0))[0], inv.transform((ext[1].x1, 0))[0]
    span = sorted(r["delta"] for r in rows if lx0 / 1.08 <= r["ratio"] <= lx1 * 1.08)
    lower, upper = max(zip(span[:-1], span[1:]), key=lambda g: g[1] - g[0])
    y_leg = (upper + lower) / 2 + max(e.height for e in ext) / fig.dpi / 2 * (y1 - y0) / h_ax
    for i, leg in enumerate(legs):
        leg.set_bbox_to_anchor((side[i], y_leg), transform=ax.transData)
    ticks = [t for t in (0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0) if x0 <= t <= x1]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f"{v:g}$\\times$"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator(range(math.ceil(y0 / 10) * 10, math.floor(y1 / 10) * 10 + 1, 10)))
    # sign in math, digits in the text font, so they match the x-tick digits
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _p=None: (f"$-${-v:.0f}" if v < 0 else f"$+${v:.0f}") if v else "0"))
    ax.set_xlabel("cost relative to MathMage (log scale)", labelpad=2.5, color=P["muted"])
    ax.set_ylabel("accuracy relative to MathMage (points)", labelpad=2, color=P["muted"])
    problems = clashes(fig, ax, rows, texts, ms_fifth / 2 + 0.6, ms_star / 2)
    for p in problems:
        print("layout:", p)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    out = style.save(fig, "frontier_v9", OUT_FIG)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--copy-to")
    args = ap.parse_args()
    rows = pairs()
    s = summary(rows)
    (T / "v9_frontier.json").write_text(json.dumps({"pairs": rows, "summary": s}, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    out = figure(rows, s, args.draft)
    print(out)
    if args.copy_to:
        shutil.copy(out[0], Path(args.copy_to) / "frontier_v9.pdf")


if __name__ == "__main__":
    main()
