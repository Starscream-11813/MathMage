"""v8b fifth wave (user-approved 2026-11-14): a prospective test of MathMage-D on new post-cutoff problems.

Both teams of the fourth wave (packages lane = open-weight roster, three gpt-oss-120b; sat26 = the 2026 team,
GPT-5-mini low, Claude Haiku 4.5, DeepSeek-V3) run, on the fifth-wave registry (data/registry_v8, built by
scripts/v8_data.py from verified transcriptions of contests none of which any earlier wave used):
  v8b_fresh_mm   stage 0 and MathMage-16's frozen maximal run (mu = 0), exactly as the fourth wave's fresh_mm job
  v8b_sc_best    (sat26) GPT-5-mini self-consistency, five samples, exactly as the fourth wave's fresh_sc_best
  v8b_usc_p      USC shown the coder's program (v7's prompt); without a program answer, the original USC prompt
  v8b_moa_p      MoA shown the program (v7's prompts); without a program answer, the original MoA prompts
  v8b_debate_p   one revision round in which every member sees the others' stage-0 solutions and the program (v7's
                 prompt; without a program answer, the original debate prompt); the program joins the final
                 plurality as a non-revising voter
MathMage-D (scripts/v8_mathmage_d.py with the frozen artifact program_v8/mathmage_d_artifact.json) is scored by replay
on the v8b_fresh_mm records and the v8b_debate_p round-2 revisions: a revision's prompt holds only stage-0 material,
so the revision MathMage-D would buy is the one the member wrote here (paper/v8_results.py).

The frozen v6 driver is loaded as a library (as v7 does); its item and vault lookups are extended to registry_v8.
Nothing under mathmage/, the lane code copies, the earlier registries or the earlier plans and drivers changes.

    python scripts/v8_fresh.py prereg                       # plan_v8b.json (no calls)
    python scripts/v8_fresh.py check --package sat26        # verify the plan, show progress (no calls)
    python scripts/v8_fresh.py mocktest --package lane      # mock backend, temp folder (no calls)
    python scripts/v8_fresh.py run --package lane --workers 9
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGES = ("lane", "sat26")
PACKAGE = sys.argv[sys.argv.index("--package") + 1] if "--package" in sys.argv else "lane"
if PACKAGE not in PACKAGES:
    raise SystemExit("--package must be lane or sat26")
# Batch b: the fifth wave's first registry (data/registry_v8). Batch c: the prespecified second batch (HMMT November
# 2026 General, Theme and Team; data/registry_v8c), frozen in its own plan before any of its calls and pooled with b.
BATCH = sys.argv[sys.argv.index("--batch") + 1] if "--batch" in sys.argv else "b"
if BATCH not in ("b", "c"):
    raise SystemExit("--batch must be b or c")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# As in v7: the v6 grading guard binds the package's code copy and grades in a killable child; the frozen v6 driver is
# then loaded as a library, never run.
GUARD = _load("v6_worker_guarded", REPO / "scripts" / "v6_worker_guarded.py")
GUARD.install()
V6 = _load("v6_followup", REPO / "scripts" / "v6_followup.py")
V, F5 = V6.V, V6.F5

import pandas as pd  # noqa: E402

from mathmage import paths  # noqa: E402
from mathmage.data.registry import Registry  # noqa: E402
from mathmage.experiments.artifacts import digest, file_digest, read_record, seal_record  # noqa: E402
from mathmage.experiments.runner import grade_result  # noqa: E402
from mathmage.grading.equiv import cluster  # noqa: E402
from mathmage.grading.vault import AnswerVault  # noqa: E402
from mathmage.llm.client import LLMClient  # noqa: E402
from mathmage.llm.ledger import BudgetExceeded, BudgetLedger  # noqa: E402
from mathmage.llm.locking import file_lock  # noqa: E402

atomic_json = V6.atomic_json
OUT = V.LIVE / "program_v8"                       # replaced by a temporary folder in mocktest
REG8 = Path(os.environ.get("V8_REGISTRY_TEST")                                    # env override: tests only
            or (paths.DATA / ("registry_v8" if BATCH == "b" else "registry_v8c")))
PLAN_FILE = f"plan_v8{BATCH}.json"
P = f"v8{BATCH}_"                                 # job-id prefix (lane/<job> dirs are shared with plan v8a)
SOFT_STOP = 155.0                                 # global ledger guard under the $155.5 cap
LINES = {"sat26": "v8_fresh_sat", "lane": "v8_fresh_open"}
SEEDS = {"sat26": [0], "lane": list(range(8))}
PROGRAM_LABEL = "a program written for this problem, with its printed output"   # v7's label, frozen and checked
SC_BEST_K = 5
ARTIFACT = V.LIVE / "program_v8" / "mathmage_d_artifact.json"
# Planning only, per unit (fourth-wave and v7 actuals; plain and program-augmented prompts cost about the same).
PER_UNIT_USD = {"sat26": {"fresh_mm": 0.0253, "sc_best": 0.0226, "usc_p": 0.0023, "moa_p": 0.0037, "debate_p": 0.0216},
                "lane": {"fresh_mm": 0.0021, "usc_p": 0.00014, "moa_p": 0.00033, "debate_p": 0.00113}}


def now():
    return datetime.now(timezone.utc).isoformat()


# ----------------------------------------------------------------------------- registry_v8 in the v6 lookups
_REG = {}


def reg8():
    if "items" not in _REG:
        path = REG8 / "items.parquet"
        _REG["items"] = Registry.from_frame(pd.read_parquet(path)) if path.exists() else Registry([])
        _REG["vault"] = AnswerVault(pd.read_parquet(REG8 / "answers.parquet")) if path.exists() else None
    return _REG["items"]


_item_of, _vault_for = V6.item_of, V6.vault_for


def item_of(item_id):
    return reg8()[item_id] if item_id in reg8() else _item_of(item_id)


def vault_for(item_id):
    return _REG["vault"] if item_id in reg8() else _vault_for(item_id)


V6.item_of, V6.vault_for = item_of, vault_for     # V6.correct_of and V6.run_mathmage16 now see registry_v8


# ----------------------------------------------------------------------------- jobs
def units(package):
    return [(i, s) for i in sorted(it.item_id for it in reg8().all()) for s in SEEDS[package]]


def jobs(package):
    u = units(package)
    out = [{"id": f"{P}fresh_mm", "method": "mathmage16", "units": u}]
    if package == "sat26":
        out.append({"id": f"{P}sc_best", "method": "sc_best", "model": "gpt-5-mini-low", "k": SC_BEST_K, "units": u})
    out += [{"id": f"{P}{m}", "method": m, "units": u} for m in ("usc_p", "moa_p", "debate_p")]
    return out


def job_dir(package, job_id):
    return OUT / package / job_id


def job_plan_id(plan, package, job_id):
    return digest([plan["sha256"], package, job_id])


def mm_record(package, item_id, seed, plan):
    path = job_dir(package, f"{P}fresh_mm") / "agent" / V.name_of(item_id, seed, "full")
    return read_record(path, plan_id=job_plan_id(plan, package, f"{P}fresh_mm"), mode=plan.get("mode", "live"),
                       identity={"item_id": item_id, "seed": seed, "condition": "full"})


def program_of(record):
    c = next((c for c in record["candidates"] if c["id"] == "s0-tool"), None)
    return c if c is not None and c.get("valid", True) and c.get("answer") is not None else None


def program_cost(record):
    return sum(float(c.get("resource_cost_usd") or 0) for c in record["meta"]["calls"] if c.get("phase") == "verify_forward")


# ----------------------------------------------------------------------------- one unit
def run_sc(client, package, job, item, seed, record):
    """GPT-5-mini SC@5 (v6's fresh_sc_best): its stage-0 solve, an exact cache hit, plus four new samples."""
    engine = V6.engine_for(client, package, seed)
    requests = V.stage0_requests(engine, item)
    members = list(engine.members)
    member = members.index(job["model"])
    first = V.cached(client, requests[member])
    if first is None:
        raise RuntimeError(f"stage-0 request for {item.item_id} is not an exact cache hit; refusing to sample")
    calls = [V.call_entry(requests[member], first, item, k=0, reused=True)]
    calls[-1]["resource_cost_usd"] = V6.stage0_cost(record, member)
    batch = [V.variant(requests[member], f"sc:k={k}", role=f"sample={k}") for k in range(1, job["k"])]
    for k, (request, response) in enumerate(zip(batch, V.complete_all(client, batch)), 1):
        calls.append(V.call_entry(request, response, item, k=k))
    return {"job": job["id"], "method": job["method"], "item_id": item.item_id, "seed": seed, "condition": "full",
            "members": members, "model": job["model"], "calls": calls}


def run_plus(client, package, job, item, seed, record):
    """v7's program-augmented prompts; without a program answer, the original v4/v5 prompts (now new calls)."""
    engine = V6.engine_for(client, package, seed)
    requests = V.stage0_requests(engine, item)
    candidates = {c["id"]: c for c in record["candidates"]}
    members = list(engine.members)
    n = len(members)
    sols = [candidates.get(f"s0-{i}", {}).get("text") or "(no solution)" for i in range(n)]
    program = program_of(record)
    text = (program.get("text") or "") if program else ""
    out = {"job": job["id"], "method": job["method"], "item_id": item.item_id, "seed": seed, "condition": "full",
           "members": members, "stage0_answers": [candidates.get(f"s0-{i}", {}).get("answer") for i in range(n)],
           "stage0_cost_usd": sum(V6.stage0_cost(record, i) for i in range(n)),
           "program_answer": program["answer"] if program else None,
           "program_cost_usd": program_cost(record) if program else 0.0, "program_shown": bool(program)}
    calls = []
    if job["method"] == "usc_p":
        judge = engine._judge_model()
        listed = "\n\n".join(f"Response {i}: {s}" for i, s in enumerate(sols))
        if program:
            listed += f"\n\nResponse {n} ({PROGRAM_LABEL}): {text}"
        prompt = V.USC.render(problem=engine.item.problem, responses=listed)
        request = V.variant(requests[0], "usc+program" if program else "usc",
                            messages=[{"role": "user", "content": prompt}], template_id=V.USC.id, model_key=judge,
                            role="selector")
        response = client.complete(request)
        calls.append(V.call_entry(request, response, item, k=0))
        match = re.search(r"most consistent response is Response\s*(\d+)", response.text or "", re.I)
        limit = n if program else n - 1
        choice = int(match.group(1)) if match and int(match.group(1)) <= limit else None
        chosen = None if choice is None else (program["answer"] if program and choice == n
                                              else candidates.get(f"s0-{choice}", {}).get("answer"))
        out.update({"judge": judge, "choice": choice, "parsed": choice is not None, "chosen_answer": chosen})
    elif job["method"] == "moa_p":
        judge = engine._judge_model()
        listed = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sols))
        if program:
            listed += f"\n{n + 1}. ({PROGRAM_LABEL}) {text}"
        messages = [{"role": "system", "content": F5.MOA.render(responses=listed)},
                    {"role": "user", "content": F5.MOA_QUERY.render(problem=engine.item.problem,
                                                                     format_instruction=engine.item.format_instruction)}]
        request = V.variant(requests[0], "moa+program" if program else "moa", messages=messages, template_id=F5.MOA.id,
                            model_key=judge, role="aggregator")
        response = client.complete(request)
        calls.append(V.call_entry(request, response, item, k=0))
        out["judge"] = judge
    else:
        batch = []
        for i, request in enumerate(requests):
            others = "\n\n".join(f"One agent solution:\n```\n{sols[j]}\n```" for j in range(n) if j != i)
            if program:
                others += f"\n\nOne more solution, {PROGRAM_LABEL}:\n{text}"
            messages = [request.messages[0], {"role": "assistant", "content": sols[i]},
                        {"role": "user", "content": V.DEBATE.render(others=others, problem=engine.item.problem,
                                                                    format_instruction=engine.item.format_instruction)}]
            batch.append(V.variant(request, "debate+program:r2" if program else "debate:r2", messages=messages,
                                   template_id=V.DEBATE.id, role=f"member={i}"))
        for i, (request, response) in enumerate(zip(batch, V.complete_all(client, batch))):
            calls.append(V.call_entry(request, response, item, k=i))
    return {**out, "calls": calls, "program_text_sha256": digest(text)}


def plurality(answers, correct, fmt):
    """Expected plurality correctness with ties broken uniformly at random (paper/v4_results.plurality)."""
    index = [i for i in range(len(answers)) if answers[i]]
    if not index:
        return 0.0
    labels = cluster([answers[i] for i in index], fmt)
    right = {lab for i, lab in zip(index, labels) if correct[i]}
    counts = Counter(labels)
    best = max(counts.values())
    tops = [lab for lab, k in counts.items() if k == best]
    return sum(lab in right for lab in tops) / len(tops)


def grade(payload, item):
    correct = V6.correct_of(item.item_id)
    base = {"job": payload["job"], "method": payload["method"], "item_id": item.item_id, "benchmark": item.benchmark,
            "family_id": item.family_id, "split": item.split, "item_date": item.item_date, "seed": payload["seed"],
            "samples": [{"k": c["k"], "model_key": c["model_key"], "answer": c["answer"], "correct": correct(c["answer"]),
                         "resource_cost_usd": c["resource_cost_usd"], "reused_stage0": c.get("reused_stage0", False)}
                        for c in payload["calls"]],
            "new_cost_usd": sum(float(c["cost_usd"]) for c in payload["calls"])}
    if payload["method"] == "sc_best":
        s = base["samples"]
        base["resource_cost_usd"] = sum(float(c["resource_cost_usd"]) for c in payload["calls"])
        base["final_correct"] = plurality([x["answer"] for x in s], [x["correct"] for x in s], item.answer_format)
        return base
    members, program = payload["stage0_answers"], payload.get("program_answer")
    pool = members + ([program] if program else [])
    base.update({"resource_cost_usd": (sum(float(c["resource_cost_usd"]) for c in payload["calls"])
                                       + payload["stage0_cost_usd"] + payload["program_cost_usd"]),
                 "program_answer": program, "program_correct": bool(program) and correct(program),
                 "program_shown": payload.get("program_shown", False),
                 "stage0_correct": [correct(a) for a in members]})
    if payload["method"] == "usc_p":
        chosen = payload.get("chosen_answer") if payload.get("parsed") else V6.majority(pool, item.answer_format)
        base.update({"usc_parsed": bool(payload.get("parsed")), "usc_choice": payload.get("choice"),
                     "usc_answer": chosen, "usc_correct": correct(chosen), "final_correct": float(correct(chosen))})
    elif payload["method"] == "moa_p":
        call = payload["calls"][0]
        chosen = call["answer"] or V6.majority(pool, item.answer_format)
        base.update({"moa_valid": bool(call["answer"]), "moa_answer": chosen, "moa_correct": correct(chosen),
                     "moa_fallback": not call["answer"], "judge": payload.get("judge"),
                     "final_correct": float(correct(chosen))})
    else:
        if program:
            base["samples"].append({"k": len(members), "model_key": "program", "answer": program,
                                    "correct": correct(program), "resource_cost_usd": 0.0, "reused_stage0": True,
                                    "program_voter": True})
        s = base["samples"]
        base["final_correct"] = plurality([x["answer"] for x in s], [x["correct"] for x in s], item.answer_format)
    return base


def process(client, package, job, unit, plan):
    item_id, seed = unit[0], int(unit[1])
    target = job_dir(package, job["id"])
    out = target / "agent" / V.name_of(item_id, seed, "full")
    if out.exists():
        return False
    item = item_of(item_id)
    mode = "live" if client.live else "mock"
    if job["method"] == "mathmage16":
        payload, graded = V6.run_mathmage16(client, package, item, seed)
        graded["final_correct"] = float(graded["anytime"][-1]["correct"]) if graded.get("anytime") else 0.0
    else:
        record = mm_record(package, item_id, seed, plan)
        payload = run_sc(client, package, job, item, seed, record) if job["method"] == "sc_best" else \
            run_plus(client, package, job, item, seed, record)
        stopped = [c.get("error") for c in payload["calls"] if (c.get("error") or "").startswith("BudgetExceeded")]
        if stopped:                                       # never keep a unit with a call the guard refused
            raise BudgetExceeded(stopped[0])
        graded = grade(payload, item)
    atomic_json(out, seal_record(payload, plan_id=job_plan_id(plan, package, job["id"]), mode=mode))
    atomic_json(target / "graded" / out.name, graded)
    return True


# ----------------------------------------------------------------------------- plan
def frozen_state(package):
    if not ARTIFACT.exists():
        raise SystemExit("the MathMage-D artifact is missing; fit it before freezing")
    manifest = REG8 / "manifest.json"
    return {"driver_sha256": file_digest(Path(__file__)),
            "v6_runner_sha256": file_digest(REPO / "scripts" / "v6_followup.py"),
            "guard_sha256": file_digest(REPO / "scripts" / "v6_worker_guarded.py"),
            "grading_child_sha256": file_digest(REPO / "scripts" / "v6_grading_child.py"),
            "v7_driver_sha256": file_digest(REPO / "scripts" / "v7_parity.py"),
            "plans_sha256": {"v6": V6.read_plan_file("plan.json")["sha256"],
                             "v6_sat26": V6.read_plan_file("plan_sat26.json")["sha256"],
                             "v7": json.loads((V.LIVE / "program_v7" / "plan_v7.json").read_text(encoding="utf-8"))["sha256"],
                             "v8a": json.loads((V.LIVE / "program_v8" / "plan_v8a.json").read_text(encoding="utf-8"))["sha256"],
                             # batch c is bound to batch b's frozen plan, which prespecified it
                             **({"v8b": json.loads((V.LIVE / "program_v8" / "plan_v8b.json").read_text(encoding="utf-8"))["sha256"]}
                                if BATCH == "c" else {})},
            "batch": BATCH,
            "registry_v8": {"items_sha256": file_digest(REG8 / "items.parquet"),
                            "answers_sha256": file_digest(REG8 / "answers.parquet"),
                            "manifest_sha256": file_digest(manifest)},
            "mathmage_d": {"artifact_sha256": file_digest(ARTIFACT),
                           "v8_mathmage_d_sha256": file_digest(REPO / "scripts" / "v8_mathmage_d.py"),
                           "v8_fit_d_sha256": file_digest(REPO / "scripts" / "v8_fit_d.py")},
            "templates": {t.id: t.text for t in (V.DEBATE, V.USC, F5.MOA, F5.MOA_QUERY)},
            "program_label": PROGRAM_LABEL, "line": LINES[package]}


def estimate(package):
    n = len(units(package))
    per = {j["id"]: PER_UNIT_USD[package][j["id"][len(P):]] for j in jobs(package)}
    return {jid: {"units": n, "per_unit_usd": u, "expected_usd": round(u * n, 3)} for jid, u in per.items()}


def schedule_of(job_list):
    return [{**{k: v for k, v in j.items() if k != "units"}, "n_units": len(j["units"]),
             "units": [list(u) for u in j["units"]], "units_sha256": digest([list(u) for u in j["units"]])}
            for j in job_list]


ANALYSIS_PLAN = {
    "primary": [
        "D1 (2026 team: GPT-5-mini low, Claude Haiku 4.5, DeepSeek-V3; the fifth-wave fresh set, one seed) and D2 "
        "(open roster: three gpt-oss-120b; the fifth-wave fresh set x 8 seeds): MathMage-D at its frozen price mu_D "
        "vs (i) majority vote, (ii) the strongest single model's self-consistency (2026 team: GPT-5-mini SC@5; open "
        "roster: SC@5 pooled over the eight seeds' stage-0 samples, as in the fourth wave), (iii) USC + program, "
        "(iv) MoA + program and (v) debate + program; Holm across each team's five contrasts.",
        "Each contrast: paired macro difference over the fifth wave's contest cells (benchmarks weighted equally), "
        "family-clustered bootstrap 95% CI (2,000 draws; crossed with seeds for the open roster), two-sided "
        "bootstrap p (paper/v4_results.contrast, as in waves 4 and v7/v8a).",
        "Batches: the fifth wave is batch b (data/registry_v8: Purple Comet 2026, PMO 2025-26, NYSML 2026, Caltech "
        "Math Meet 2026, HMMT November 2026 Guts) and batch c (data/registry_v8c: HMMT November 2026 General, Theme "
        "and Team), each frozen in its own plan (plan_v8b.json, plan_v8c.json) before any of its calls. Batch c is "
        "transcribed and independently verified before its plan freezes and is run whatever batch b's outcomes; "
        "D1 and D2 are computed on the union of the two batches. If batch c cannot be transcribed, verified and run "
        "within this campaign's budget, D1 and D2 use batch b alone. Batch b alone is also reported."],
    "secondary": [
        "E1 (replication of the frozen method): MathMage-16 at its frozen mu* vs the same five baselines on each team "
        "(same estimator; Holm across each team's five, reported as a separate family).",
        "E2 (what peer revision adds): MathMage-D vs MathMage-16 at mu*; MathMage-D vs MathMage-16 at mu_D (no "
        "revision, same price); MathMage-D vs adaptive debate + program (the revision round skipped when the "
        "stage-0 pool, program included, is unanimous; replayed on the recorded runs at no cost).",
        "E3 (cost): each method's mean resource cost per problem; MathMage-D's cost as a share of debate + "
        "program's; MathMage-D's price curve (one maximal replay) at each baseline's mean cost (descriptive).",
        "E4 (ablations, descriptive): MathMage-D with single revisions only; MathMage-D at mu = 0; MathMage-D "
        "with the revisions counted as independent responses (no echo term).",
        "E5 (descriptive): MathMage-D and debate + program pooled over the fourth wave's fresh sets (development "
        "data; revision parameters cross-fitted by family) and the fifth wave."],
    "rules": [
        "Units are fixed by each batch's plan: the problems of its registry; open roster x seeds 0-7, 2026 team x "
        "seed 0. Sample sizes are fixed; no optional stopping and no added data after results (batch c is fixed "
        "here, before any fifth-wave call).",
        "MathMage-D is frozen in runs/live_20261018/program_v8/mathmage_d_artifact.json (hash bound here) together "
        "with scripts/v8_mathmage_d.py: MathMage-16 unchanged up to its stop at mu_D; then, while some member has "
        "not revised, the controller buys a peer revision (one member) or a round (every member not yet revised), "
        "the option with the highest value of computation per estimated dollar, while value >= 0.002 and value per "
        "dollar >= mu_D; the answer is the posterior mode with revisions scored by the echo-aware likelihood. "
        "Revision parameters, mu_D and per-model revision cost estimates were fitted on the fourth wave's fresh "
        "sets before any fifth-wave call.",
        "MathMage-D is scored by replay: a peer revision shows the member its teammates' stage-0 solutions and the "
        "coder's program (or no program when it returned no answer) and is exactly one recorded debate + program "
        "round-2 call of the same unit, because that prompt contains only stage-0 material; MathMage-D is charged "
        "the recorded cost of every revision it buys and nothing for the others.",
        "MathMage-16's outcomes at any price are prefixes of its recorded maximal run (Proposition 4).",
        "USC + program and MoA + program use the frozen judge; when the program returned no answer they are the "
        "original USC and MoA prompts; debate + program: every member revises once and the program joins the final "
        "plurality as a non-revising voter (ties uniform at random). Cost per unit = members' stage-0 calls + the "
        "program's call + the baseline's new calls.",
        "Interim accuracy shown on the progress dashboard while the jobs run is descriptive only; no decision depends "
        "on it.",
        "Verification: every batch-b answer was recomputed on its transcribed statement and matched the official key; "
        "for four contests an independent verifier also re-checked every statement against the page images. The "
        "independent check of the HMMT November 2026 Guts transcription completes after this freeze; any item it "
        "finds mistranscribed is reported, and the primary contrasts are recomputed without it as a sensitivity "
        "analysis.",
        "Timing disclosure: this plan is frozen after MathMage-D was designed and fitted on the fourth wave's fresh "
        "sets and after the v8a parity runs started; no fifth-wave outcome of any method was observed.",
        "Every job and contrast of this plan is reported whatever its outcome."]}

APPROVAL = ("User decisions of 2026-11-14 (AskUserQuestion, after a mock ARR review): budget 'Fit current credit, "
            "~$34' (cap raised to $155.5; lines v8_fresh_open $6, v8_fresh_sat $14), MathMage-D 'as the headline', "
            "deadline about one week; scope: a fifth fresh wave of new post-cutoff problems on both teams with "
            "program-augmented baselines and the strongest member's self-consistency.")


def read_plan():
    plan = json.loads((OUT / PLAN_FILE).read_text(encoding="utf-8"))
    if plan["sha256"] != digest({k: v for k, v in plan.items() if k != "sha256"}):
        raise ValueError("v8b plan hash changed")
    return plan


def load_plan(package):
    plan = read_plan()
    V6.load_plan(package)
    expected, current = plan["frozen"][package], frozen_state(package)
    for key, value in expected.items():
        if current[key] != value:
            raise ValueError(f"{key} differs from the frozen v8b plan; the run must not proceed")
    scheduled = {j["id"]: j["units_sha256"] for j in plan["jobs"][package]}
    for job in jobs(package):
        if scheduled.get(job["id"]) != digest([list(u) for u in job["units"]]):
            raise ValueError(f"units of {job['id']} differ from the frozen v8b plan")
    return plan


def package_state(package):
    command = [sys.executable, str(Path(__file__)), "state", "--package", package]
    result = subprocess.run(command, cwd=str(REPO), capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return json.loads(result.stdout.strip().splitlines()[-1])


def prereg():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / PLAN_FILE
    if path.exists():
        raise SystemExit(f"{path.name} exists; the v8b plan is frozen")
    states = {p: package_state(p) for p in PACKAGES}
    plan = {"created_at_utc": now(), "mode": "live", "approval": APPROVAL,
            "frozen": {p: s["frozen"] for p, s in states.items()},
            "jobs": {p: schedule_of(s["jobs"]) for p, s in states.items()},
            "estimates": {p: s["estimate"] for p, s in states.items()},
            "budget": {"soft_stop_usd": SOFT_STOP, "lines": LINES,
                       "spent_before_usd": BudgetLedger().summary()["spent_total"]},
            "mathmage_d_artifact": json.loads(ARTIFACT.read_text(encoding="utf-8"))["teams"],
            "analysis_plan": ANALYSIS_PLAN}
    plan["sha256"] = digest(plan)
    atomic_json(path, plan)
    lines = [f"# v8{BATCH} fifth-wave plan, batch {BATCH} (sha256 `{plan['sha256']}`)", "",
             f"Frozen {plan['created_at_utc']} before any call of this batch. {APPROVAL}", "",
             "| Package | Job | Units | Expected USD |", "|---|---|---|---|"]
    for package, schedule in plan["jobs"].items():
        for job in schedule:
            lines.append(f"| {package} | {job['id']} | {job['n_units']} | {plan['estimates'][package][job['id']]['expected_usd']:.2f} |")
    lines += ["", f"Ledger lines: {LINES}; soft stop ${SOFT_STOP}; spend before ${plan['budget']['spent_before_usd']:.2f}.", ""]
    for section, entries in ANALYSIS_PLAN.items():
        lines += [f"## {section.capitalize()}", ""] + [f"- {e}" for e in entries] + [""]
    (OUT / f"PLAN_v8{BATCH}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    total = sum(j["expected_usd"] for s in plan["estimates"].values() for j in s.values())
    print(json.dumps({"file": path.name, "sha256": plan["sha256"], "total_usd": round(total, 2)}, indent=1))


# ----------------------------------------------------------------------------- guard and workers
class Guard:
    """Stop on STOP_B, any provider fault, unreconciled billing or the global soft stop (as in v6/v7)."""

    def __init__(self, package):
        self.package, self.ledger = package, BudgetLedger()
        self.attention = OUT / f"provider_attention_{package}_{BATCH}.json"
        self.lock = threading.RLock()

    def reason(self):
        if (OUT / f"STOP_{BATCH.upper()}").exists():
            return f"STOP_{BATCH.upper()} requested"
        if self.attention.exists():
            return "provider attention recorded"
        balance = self.ledger.summary()
        if balance["unreconciled_calls"] or balance["spent_total"] + balance["pending_total"] >= SOFT_STOP:
            return "global spending or billing guard"
        return None

    def install(self):
        original, guard = LLMClient.complete, self

        def guarded(client, request):
            if client.live:
                why = guard.reason()
                if why:
                    raise BudgetExceeded(f"v8b stopped: {why}")
            response = original(client, request)
            if client.live and not response.cached and (response.error or response.billing_uncertain):
                if (response.error or "").startswith("BudgetExceeded"):
                    return response
                with guard.lock:
                    if not guard.attention.exists():
                        atomic_json(guard.attention, {
                            "time_utc": now(), "model": request.model_key, "sample_tag": request.sample_tag,
                            "item_id": request.meta.get("item_id"), "error": response.error,
                            "billing_uncertain": response.billing_uncertain, "attempts": response.attempts,
                            "cost_usd": response.cost_usd, "generation_id": response.generation_id})
                raise BudgetExceeded("v8b provider health gate; see provider attention file")
            return response
        LLMClient.complete = guarded
        return original


def worker(package, index, count):
    plan = load_plan(package)
    guard = Guard(package)
    state = {"package": package, "index": index, "of": count, "pid": os.getpid(), "done": 0, "status": "running",
             "started_at_utc": now(), "plan_sha256": plan["sha256"]}
    status = OUT / "workers" / f"{package}_{BATCH}{index}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    client = LLMClient(experiment=LINES[package], live=True)
    original = guard.install()
    try:
        for unit in units(package):                       # unit-major: MathMage-16 first, then every baseline
            item_id, seed = unit[0], int(unit[1])
            if V.partition(item_id, seed, count) != index:
                continue
            for job in jobs(package):
                why = guard.reason()
                if why:
                    state["status"] = f"stopped: {why}"
                    return
                try:
                    done = process(client, package, job, unit, plan)
                except BudgetExceeded as exc:
                    state["status"] = f"stopped: {exc}"
                    return
                state["done"] += bool(done)
                state["current"] = f"{job['id']} {item_id} s{seed}"
                state["updated_at_utc"] = now()
                atomic_json(status, state)
        state["status"] = "complete"
    finally:
        state["updated_at_utc"] = now()
        atomic_json(status, state)
        LLMClient.complete = original
        client.close()


def remaining(package, plan):
    left = 0
    for job in plan["jobs"][package]:
        directory = OUT / package / job["id"] / "graded"
        left += job["n_units"] - (len(list(directory.glob("*.json"))) if directory.exists() else 0)
    return left


def run(package, count):
    plan = load_plan(package)
    (OUT / "workers").mkdir(parents=True, exist_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    processes = []
    for index in range(count):
        log = open(OUT / "workers" / f"{package}_{BATCH}{index}.log", "a", encoding="utf-8")
        processes.append(subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__)), "worker", "--package", package, "--batch", BATCH,
             "--index", str(index), "--count", str(count)], cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=flags))
    while any(p.poll() is None for p in processes):
        time.sleep(15)
    left = remaining(package, plan)
    result = {"time_utc": now(), "package": package, "plan": plan["sha256"], "remaining_units": left,
              "exit_codes": [p.returncode for p in processes]}
    if left == 0:
        atomic_json(OUT / f"done_{package}_{BATCH}.json", result)
    print(json.dumps(result))


def check(package):
    plan = load_plan(package)
    balance = BudgetLedger().summary()
    done = {j["id"]: len(list((job_dir(package, j["id"]) / "graded").glob("*.json")))
            if (job_dir(package, j["id"]) / "graded").exists() else 0 for j in jobs(package)}
    print(json.dumps({"plan": plan["sha256"], "package": package, "line": LINES[package],
                      "remaining_usd": BudgetLedger().remaining(LINES[package]), "spent_total": balance["spent_total"],
                      "pending": balance["pending_calls"], "unreconciled": balance["unreconciled_calls"],
                      "done": done, "units": len(units(package))}, indent=1))


def mocktest(package):
    """Every job on the mock backend for a few units (temp folder); reports program/no-program coverage."""
    global OUT
    tmp = Path(tempfile.mkdtemp(prefix="v8b_mock_"))
    OUT = tmp
    plan = {"mode": "mock", "sha256": digest(["v8b-mock", package])}
    client = LLMClient(experiment="smoke", live=False, cache_path=tmp / "cache.sqlite", ledger_path=tmp / "ledger.jsonl",
                       log_directory=tmp / "calls")
    report = {}
    for unit in units(package)[:3]:
        for job in jobs(package):
            try:
                process(client, package, job, unit, plan)
                row = json.loads((job_dir(package, job["id"]) / "graded" / V.name_of(unit[0], unit[1], "full"))
                                 .read_text(encoding="utf-8"))
                report[f"{job['id']} {unit[0]} s{unit[1]}"] = {
                    "final_correct": row.get("final_correct"), "program_shown": row.get("program_shown"),
                    "n_samples": len(row.get("samples", [])), "resource_cost_usd": row.get("resource_cost_usd")}
            except Exception as exc:  # noqa: BLE001 - report every failing path
                report[f"{job['id']} {unit[0]} s{unit[1]}"] = f"FAILED: {type(exc).__name__}: {exc}"
    client.close()
    print(json.dumps({"tmp": str(tmp), "report": report}, indent=1, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prereg", "state", "check", "worker", "run", "mocktest"])
    parser.add_argument("--package", default="lane", choices=list(PACKAGES))
    parser.add_argument("--batch", default="b", choices=["b", "c"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    try:
        if args.command == "prereg":
            prereg()
        elif args.command == "state":
            print(json.dumps({"frozen": frozen_state(args.package), "jobs": jobs(args.package),
                              "estimate": estimate(args.package)}))
        elif args.command == "check":
            check(args.package)
        elif args.command == "mocktest":
            mocktest(args.package)
        elif args.command == "run":
            run(args.package, args.workers)
        else:
            with file_lock(OUT / f".worker_{args.package}_{BATCH}{args.index}.lock"):
                worker(args.package, args.index, args.count)
    finally:
        GUARD.CHILD.shutdown()
        GUARD.PARSE_CHILD.shutdown()


if __name__ == "__main__":
    main()
