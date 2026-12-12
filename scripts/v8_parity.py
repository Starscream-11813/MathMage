"""v8a parity follow-up: program-augmented baselines on the evaluation sets that v7 did not cover.

v7 (scripts/v7_parity.py) showed universal self-consistency, mixture-of-agents and one-round debate the coder's
executed program on the two fresh sets only. v8a gives the same baselines the same program, with v7's prompt
construction unchanged, on the other four sets of the paper's main table:

  package lane   open roster (three gpt-oss-120b; code copy lanes/open_weight)                line v8_parity_open
                 E2 (AIME 2024 and 2025 x seeds 0-7, MATH-500 100 x seed 0; 580 units) and open MathArena 2025-26
                 (AIME 2025, HMMT Nov 2025, BRUMO, CMIMC and SMT 2025, AIME 2026, HMMT Feb 2026 x 8 seeds; 1,968
                 units), AIME 2025 shared: 2,308 distinct (problem, seed) units.
                 jobs usc_p, moa_p, debate_p
  package main   SAT-style team (o3-mini low, Claude Haiku 4.5, DeepSeek-V3; repository-root code)   line v8_parity_sat
                 E1 (237 problems) and SAT MathArena 2025-26 (216; 63 shared with E1): 390 problems, seed 0.
                 jobs usc_p, moa_p (judge: the frozen judge, Claude Haiku 4.5), debate_p_partial

OpenAI retired o3-mini before v6 (every request returned HTTP 404 model_not_found), so it is never requested: the
driver refuses any request to it before cache, ledger or provider access. On the SAT-style team the debate is
therefore partial: Claude Haiku 4.5 and DeepSeek-V3 each revise once with v7's debate + program prompt (they see the
other members' stage-0 solutions, o3-mini's included, and the labelled program); o3-mini does not revise and its
stage-0 answer is a fixed voter; the final plurality is over o3-mini's stage-0 answer, the two revisions and the
program. On the open roster no member is retired and debate_p is v7's debate + program.

The program shown is the coder's stage-0 program and its printed output from the unit's sealed MathMage-16 record
(program_open/e2, program_v3/e1_primary, program_v4/new_e{1,2}_mathmage_{nov,apr}), labelled as a program;
certificate checks are not shown. When the program returned no answer, a baseline's inputs equal its original's
(the v4/v5 run on the same units) and the original's sealed output is reused (no call); for the partial debate, the
original debate's Haiku and DeepSeek revisions (whose prompts then equal the partial-debate prompt without the
program) and o3-mini's stage-0 answer are reused.

Every graded row carries final_correct (USC, MoA: the selected or aggregated answer's correctness; debate: the
expected plurality correctness with ties broken uniformly at random, as paper/v4_results.debate_outcomes computes),
resource_cost_usd and new_cost_usd, and the evaluation sets its benchmark belongs to.

The plan (program_v8/plan_v8a.json) freezes this driver's hash, the grading guard, the v4/v5/v7 plan hashes, the
v4/v5 frozen code and data state (budget.yaml aside), v7's prompt construction (driver hash, templates, program
label), the units, the ledger lines and the analysis plan, before any call. Nothing under mathmage/, the lane code
copies, the registries, configs or any frozen run changes; v4's and v5's load_plan are never called (v4's frozen
state hashes budget.yaml, which the v6/v7 lines changed), and inherited_state checks everything else they froze.

    python scripts/v8_parity.py state --package main         # frozen state, schedule and estimate (no calls)
    python scripts/v8_parity.py estimate --package lane      # planning estimate only (no calls)
    python scripts/v8_parity.py mocktest --package main      # mock backend, temporary folder (no calls)
    python scripts/v8_parity.py prereg                       # plan_v8a.json (no calls)
    python scripts/v8_parity.py check --package lane         # verify the plan, show progress (no calls)
    python scripts/v8_parity.py run --package lane --workers 11
    python scripts/v8_parity.py worker --package main --index 0 --count 5
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGES = ("lane", "main")
PACKAGE_ROOTS = {"lane": REPO / "lanes" / "open_weight", "main": REPO}
PACKAGE = sys.argv[sys.argv.index("--package") + 1] if "--package" in sys.argv else "lane"
if PACKAGE not in PACKAGES:
    raise SystemExit("--package must be lane or main")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The grading guard binds the package's code copy first (main: the repository root; lane: lanes/open_weight) and
# runs the frozen exact_correct in a killable child (as v6/v7 do); the frozen v4/v5 runners are then loaded as
# libraries in the package's mode (they read --package at import), never run.
GUARD = _load("v8_worker_guarded", REPO / "scripts" / "v8_worker_guarded.py")
GUARD.install()
import mathmage  # noqa: E402

if Path(mathmage.__file__).resolve().parents[1] != PACKAGE_ROOTS[PACKAGE].resolve():
    raise SystemExit(f"the {PACKAGE} package did not load from {PACKAGE_ROOTS[PACKAGE]}")
_argv = sys.argv
sys.argv = [sys.argv[0], "--package", PACKAGE]
V = _load("v4_followup", REPO / "scripts" / "v4_followup.py")
F5 = _load("v5_followup", REPO / "scripts" / "v5_followup.py")
sys.argv = _argv

import numpy as np  # noqa: E402

from mathmage import paths  # noqa: E402
from mathmage.experiments.artifacts import digest, file_digest, read_record, seal_record  # noqa: E402
from mathmage.grading.vault import load_vault  # noqa: E402
from mathmage.grading.verify import grade_answer  # noqa: E402
from mathmage.llm.client import LLMClient  # noqa: E402
from mathmage.llm.ledger import BudgetExceeded, BudgetLedger  # noqa: E402
from mathmage.llm.locking import file_lock  # noqa: E402
from mathmage.llm.mock import MockBackend  # noqa: E402
from mathmage.llm.types import cache_key, resolve  # noqa: E402

V.atomic_json = F5.retrying(V.atomic_json)          # Windows-safe atomic writes (v4 amendment 3)
atomic_json = V.atomic_json

V8_LIVE = V.LIVE / "program_v8"
OUT = V8_LIVE                          # replaced by a temporary folder in mocktest
PLAN_FILE = "plan_v8a.json"
SOFT_STOP = 155.0                      # global ledger guard under the $155.5 cap
LINES = {"lane": "v8_parity_open", "main": "v8_parity_sat"}
METHODS = {"lane": ("usc_p", "moa_p", "debate_p"), "main": ("usc_p", "moa_p", "debate_p_partial")}
KIND = {"usc_p": "usc", "moa_p": "moa", "debate_p": "debate", "debate_p_partial": "debate"}
PROGRAM_LABEL = "a program written for this problem, with its printed output"       # v7's, checked against plan_v7
TAGS = {"usc": "usc+program", "moa": "moa+program", "debate": "debate+program:r2"}   # v7's sample tags
ORIGINAL_TAGS = {"usc": "usc", "moa": "moa", "debate": "debate:r2"}                 # v4/v5's (identity checks only)
RETIRED = ("o3-mini-low",)             # HTTP 404 model_not_found since 2026-10-24: never requested
PROMPT_GROWTH = 1.07                   # planning only: v7 measured the program text adding 0-7% per unit
PLAN_PATHS = {"v4": V.V4 / "plan.json", "v5": V.LIVE / "program_v5" / "plan.json",
              "v7": V.LIVE / "program_v7" / "plan_v7.json"}
WAVE_ROOTS = {"v4": V.V4, "v5": V.LIVE / "program_v5"}

# Each package's units come in segments: (segment, the sealed MathMage-16 run whose stage-0 solutions and program
# the baselines see, the frozen v4 job whose unit list the segment takes).
SEGMENTS = {
    "lane": (("e2", "primary", "e2_usc"), ("nov", "new_e2_mathmage_nov", "new_e2_mathmage_nov"),
             ("apr", "new_e2_mathmage_apr", "new_e2_mathmage_apr")),
    "main": (("e1", "primary", "e1_usc"), ("nov", "new_e1_mathmage_nov", "new_e1_mathmage_nov"),
             ("apr", "new_e1_mathmage_apr", "new_e1_mathmage_apr"))}
# The original (program-free) run of each baseline on each segment, as (wave, job id): reused when the program gave
# no answer, and the reference of the secondary 'value of the program' contrasts.
ORIGINALS = {
    "lane": {"usc_p": {"e2": ("v4", "e2_usc"), "nov": ("v4", "new_e2_usc_nov"), "apr": ("v5", "apr_e2_usc")},
             "moa_p": {"e2": ("v5", "e2_moa"), "nov": ("v5", "nov_e2_moa"), "apr": ("v5", "apr_e2_moa")},
             "debate_p": {"e2": ("v4", "e2_debate"), "nov": ("v4", "new_e2_debate_nov"),
                          "apr": ("v5", "apr_e2_debate")}},
    "main": {"usc_p": {"e1": ("v4", "e1_usc"), "nov": ("v4", "new_e1_usc_nov"), "apr": ("v5", "apr_e1_usc")},
             "moa_p": {"e1": ("v5", "e1_moa"), "nov": ("v5", "nov_e1_moa"), "apr": ("v5", "apr_e1_moa")},
             "debate_p_partial": {"e1": ("v4", "e1_debate"), "nov": ("v4", "new_e1_debate_nov"),
                                  "apr": ("v5", "apr_e1_debate")}}}
# Evaluation sets of the analysis plan, by benchmark (a unit enters every set its benchmark belongs to), and their
# sizes in units (checked when the schedule is built).
SETS = {"lane": {"E2": ("aime_2024", "aime_2025", "math500"),
                 "open_matharena": ("aime_2025", "hmmt_nov_2025", "brumo_2025", "cmimc_2025", "smt_2025",
                                    "aime_2026", "hmmt_feb_2026")},
        "main": {"E1": ("aime_2024", "aime_2025", "aime_2026", "hmmt_feb_2026", "tqa_phys"),
                 "sat_matharena": ("aime_2026", "hmmt_feb_2026", "hmmt_nov_2025", "brumo_2025", "cmimc_2025",
                                   "smt_2025")}}
SIZES = {"lane": {"units": 2308, "E2": 580, "open_matharena": 1968},
         "main": {"units": 390, "E1": 237, "sat_matharena": 216}}


def now():
    return datetime.now(timezone.utc).isoformat()


# ----------------------------------------------------------------------------- frozen plans and records
_CACHE = {}


def read_plan_file(path, label):
    """A frozen plan file, checked against its own sha256 (the code and data checks are in inherited_state)."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan["sha256"] != digest({k: v for k, v in plan.items() if k != "sha256"}):
        raise ValueError(f"the {label} plan hash changed")
    return plan


def plans():
    if "plans" not in _CACHE:
        _CACHE["plans"] = {label: read_plan_file(path, label) for label, path in PLAN_PATHS.items()}
    return _CACHE["plans"]


def item_of(item_id):
    base = V.load_registry()
    if item_id in base:
        return base[item_id]
    if "ext" not in _CACHE:
        _CACHE["ext"] = V.ext_registry()
    return _CACHE["ext"][item_id]


def vault_for(item_id):
    """The frozen base vault or the v4 extension vault (each loaded once)."""
    if item_id in V.load_registry():
        return load_vault()
    if "ext_vault" not in _CACHE:
        _CACHE["ext_vault"] = V.ext_vault()
    return _CACHE["ext_vault"]


def correct_of(item_id):
    vault = vault_for(item_id)
    return lambda answer: bool(answer) and grade_answer(item_id, answer, vault).correct


def sets_of(package, benchmark):
    return [name for name, benchmarks in SETS[package].items() if benchmark in benchmarks]


def segments(package):
    """[{segment, source, units}] from the frozen v4 plan; every original must cover exactly its segment's units."""
    key = ("segments", package)
    if key in _CACHE:
        return _CACHE[key]
    frozen = {wave: {j["id"]: j for j in plans()[wave]["jobs"][package]} for wave in ("v4", "v5")}
    out, seen = [], set()
    for name, source, units_job in SEGMENTS[package]:
        units = [(u[0], int(u[1])) for u in frozen["v4"][units_job]["units"]]
        sha = digest([list(u) for u in units])
        for method in METHODS[package]:
            wave, job = ORIGINALS[package][method][name]
            original = frozen[wave][job]
            if original.get("source") != source or original["units_sha256"] != sha:
                raise ValueError(f"{wave}/{job} does not cover segment {name} ({source}) of {package}")
        if seen & set(units):
            raise ValueError(f"segment {name} of {package} overlaps an earlier segment")
        seen |= set(units)
        out.append({"segment": name, "source": source, "units": units})
    counts = Counter(s for u in seen for s in sets_of(package, item_of(u[0]).benchmark))
    found = {"units": len(seen), **{name: counts[name] for name in SETS[package]}}
    if found != SIZES[package] or any(not sets_of(package, item_of(u[0]).benchmark) for u in seen):
        raise ValueError(f"{package} units do not form the planned sets: {found} != {SIZES[package]}")
    _CACHE[key] = out
    return out


def segment_of(package, item_id, seed):
    key = ("segment_of", package)
    if key not in _CACHE:
        _CACHE[key] = {u: s for s in segments(package) for u in s["units"]}
    return _CACHE[key][(item_id, int(seed))]


def source_record(package, segment, item_id, seed):
    """The sealed MathMage-16 record (stage-0 solutions, program, checkpoint) of the unit (v3/open primary or v4)."""
    return V.stage0_record({"source": segment["source"]}, package, item_id, seed, plans()["v4"])


def original_record(package, wave, job, item_id, seed):
    """The sealed v4/v5 record of the program-free baseline this job augments."""
    path = WAVE_ROOTS[wave] / job / "agent" / V.name_of(item_id, seed, "full")
    return read_record(path, plan_id=digest([plans()[wave]["sha256"], package, job]), mode="live",
                       identity={"item_id": item_id, "seed": seed, "condition": "full"})


def program_of(record):
    """The coder's stage-0 program candidate when it returned an answer (the pool of the vote + program row)."""
    c = next((c for c in record["candidates"] if c["id"] == "s0-tool"), None)
    return c if c is not None and c.get("valid", True) and c.get("answer") is not None else None


def program_cost(record):
    return sum(float(c.get("resource_cost_usd") or 0) for c in record["meta"]["calls"]
               if c.get("phase") == "verify_forward")


def programmed_units(package):
    """The units whose program returned an answer (they make calls; the rest reuse their originals)."""
    key = ("programmed", package)
    if key not in _CACHE:
        _CACHE[key] = {u for s in segments(package) for u in s["units"]
                       if program_of(source_record(package, s, *u)) is not None}
    return _CACHE[key]


# ----------------------------------------------------------------------------- jobs
def jobs(package):
    segs = segments(package)
    units = [u for s in segs for u in s["units"]]
    return [{"id": method, "method": method, "kind": KIND[method],
             "segments": [{"segment": s["segment"], "source": s["source"], "n_units": len(s["units"]),
                           "original": "/".join(ORIGINALS[package][method][s["segment"]])} for s in segs],
             "units": units} for method in METHODS[package]]


def job_dir(package, job_id):
    return OUT / package / job_id


def job_plan_id(plan, package, job_id):
    return digest([plan["sha256"], package, job_id])


def offline_client(folder, backend=None):
    """A mock client whose cache, ledger and call log live in ``folder`` (never the shared live files)."""
    return LLMClient(experiment="smoke", live=False, backend=backend, cache_path=Path(folder) / "cache.sqlite",
                     ledger_path=Path(folder) / "ledger.jsonl", log_directory=Path(folder) / "calls")


def team_roles(package):
    """The frozen engine's members and judge (no call; a mock client in a temporary folder)."""
    key = ("roles", package)
    if key not in _CACHE:
        with tempfile.TemporaryDirectory(prefix="v8_roles_", ignore_cleanup_errors=True) as folder:
            client = offline_client(folder)
            try:
                engine = V.engine_for(client, package, 0)
                _CACHE[key] = (list(engine.members), engine._judge_model())
            finally:
                client.close()
    return _CACHE[key]


# ----------------------------------------------------------------------------- the retired-model refusal
class RetiredModelRequested(BudgetExceeded):
    """A request named a retired model; it is refused before any cache, ledger or provider access. As a
    BudgetExceeded it stops a worker (and a concurrent batch) without sealing the unit."""


def refuse_retired(request, attention=None):
    if request.model_key in RETIRED:
        if attention is not None and not attention.exists():
            atomic_json(attention, {"time_utc": now(), "model": request.model_key, "sample_tag": request.sample_tag,
                                    "item_id": request.meta.get("item_id"),
                                    "error": "retired model requested; refused before any call"})
        raise RetiredModelRequested(f"{request.model_key} is retired and is never requested ({request.sample_tag})")


def install_refusal(tally=None):
    """Mock runs: refuse retired models and count the requests that reach the client (by model)."""
    original = LLMClient.complete

    def refusing(client, request):
        refuse_retired(request)
        if tally is not None:
            tally[request.model_key] += 1
        return original(client, request)
    LLMClient.complete = refusing
    return original


# ----------------------------------------------------------------------------- one unit
def build_requests(kind, engine, requests, sols, program_text, tag, revisers):
    """The baseline's new requests as (k, request), built exactly as scripts/v7_parity.py run_unit builds them.
    ``program_text=None`` leaves the program out, which renders the original v4/v5 prompt; it is used only to show
    that a reused original saw the same inputs (mocktest). Debate: only the revising members are asked."""
    n = len(sols)
    if kind == "usc":
        judge = engine._judge_model()
        listed = "\n\n".join(f"Response {i}: {s}" for i, s in enumerate(sols))
        if program_text is not None:
            listed += f"\n\nResponse {n} ({PROGRAM_LABEL}): {program_text}"
        prompt = V.USC.render(problem=engine.item.problem, responses=listed)
        return [(0, V.variant(requests[0], tag, messages=[{"role": "user", "content": prompt}],
                              template_id=V.USC.id, model_key=judge, role="selector"))]
    if kind == "moa":
        judge = engine._judge_model()
        listed = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sols))
        if program_text is not None:
            listed += f"\n{n + 1}. ({PROGRAM_LABEL}) {program_text}"
        messages = [{"role": "system", "content": F5.MOA.render(responses=listed)},
                    {"role": "user", "content": F5.MOA_QUERY.render(problem=engine.item.problem,
                                                                     format_instruction=engine.item.format_instruction)}]
        return [(0, V.variant(requests[0], tag, messages=messages, template_id=F5.MOA.id, model_key=judge,
                              role="aggregator"))]
    batch = []
    for i in revisers:
        others = "\n\n".join(f"One agent solution:\n```\n{sols[j]}\n```" for j in range(n) if j != i)
        if program_text is not None:
            others += f"\n\nOne more solution, {PROGRAM_LABEL}:\n{program_text}"
        messages = [requests[i].messages[0], {"role": "assistant", "content": sols[i]},
                    {"role": "user", "content": V.DEBATE.render(others=others, problem=engine.item.problem,
                                                                format_instruction=engine.item.format_instruction)}]
        batch.append((i, V.variant(requests[i], tag, messages=messages, template_id=V.DEBATE.id,
                                   role=f"member={i}")))
    return batch


def unit_inputs(client, package, item, seed, record):
    """The frozen engine's stage-0 requests and the record's member solutions (as v7 renders them)."""
    engine = V.engine_for(client, package, seed)
    requests = V.stage0_requests(engine, item)
    candidates = {c["id"]: c for c in record["candidates"]}
    members = list(engine.members)
    sols = [candidates.get(f"s0-{i}", {}).get("text") or "(no solution)" for i in range(len(members))]
    revisers = [i for i, m in enumerate(members) if m not in RETIRED]
    return engine, requests, candidates, members, sols, revisers


def run_unit(client, package, job, item, seed):
    segment = segment_of(package, item.item_id, seed)
    record = source_record(package, segment, item.item_id, seed)
    engine, requests, candidates, members, sols, revisers = unit_inputs(client, package, item, seed, record)
    n, kind = len(members), job["kind"]
    program = program_of(record)
    wave, original_job = ORIGINALS[package][job["method"]][segment["segment"]]
    out = {"job": job["id"], "method": job["method"], "item_id": item.item_id, "seed": seed, "condition": "full",
           "segment": segment["segment"], "source": segment["source"], "original": f"{wave}/{original_job}",
           "members": members, "stage0_answers": [candidates.get(f"s0-{i}", {}).get("answer") for i in range(n)],
           "stage0_cost_usd": sum(V.stage0_cost(record, i) for i in range(n)),
           "program_answer": program["answer"] if program else None, "program_cost_usd": program_cost(record)}
    if kind == "debate" and len(revisers) < n:        # SAT-style team: o3-mini's stage-0 answer is a fixed voter
        out["fixed_voters"] = [{"k": i, "model_key": members[i], "answer": out["stage0_answers"][i]}
                               for i in range(n) if i not in revisers]
    if program is None:                       # inputs equal the original's: reuse its sealed output (no call)
        original = original_record(package, wave, original_job, item.item_id, seed)
        keep = {k: original[k] for k in ("judge", "choice", "parsed", "chosen_answer") if k in original}
        calls = [{**c, "cost_usd": 0.0, "reused_original": True} for c in original["calls"]
                 if c["model_key"] not in RETIRED]  # the partial debate drops o3-mini's revision
        if kind == "debate" and sorted(c["k"] for c in calls) != revisers:
            raise ValueError(f"{wave}/{original_job} {item.item_id} s{seed}: revisions do not match the revisers")
        return {**out, **keep, "calls": calls, "reused_from": f"{wave}/{original_job}"}
    text = program.get("text") or ""
    batch = build_requests(kind, engine, requests, sols, text, TAGS[kind], revisers)
    if kind == "debate":
        responses = V.complete_all(client, [request for _, request in batch])
    else:
        responses = [client.complete(batch[0][1])]
    calls = [V.call_entry(request, response, item, k=k) for (k, request), response in zip(batch, responses)]
    if kind == "usc":
        match = re.search(r"most consistent response is Response\s*(\d+)", responses[0].text or "", re.I)
        choice = int(match.group(1)) if match and int(match.group(1)) <= n else None
        chosen = None if choice is None else (program["answer"] if choice == n
                                              else candidates.get(f"s0-{choice}", {}).get("answer"))
        out.update({"judge": batch[0][1].model_key, "choice": choice, "parsed": choice is not None,
                    "chosen_answer": chosen})
    elif kind == "moa":
        out["judge"] = batch[0][1].model_key
    return {**out, "calls": calls, "program_text_sha256": digest(text)}


def majority(answers, answer_format):
    """The v4/v5 fallback vote: plurality of the usable answers, ties to the earliest (pool order)."""
    usable = [a for a in answers if a]
    if not usable:
        return None
    labels = V.cluster(usable, answer_format)
    return usable[max(range(len(usable)), key=lambda j: (labels.count(labels[j]), -j))]


def plurality(answers, correct, answer_format):
    """Expected plurality correctness with ties broken uniformly at random (paper/v4_results.plurality)."""
    index = [i for i in range(len(answers)) if answers[i]]
    if not index:
        return 0.0
    labels = V.cluster([answers[i] for i in index], answer_format)
    right = {lab for i, lab in zip(index, labels) if correct[i]}
    counts = Counter(labels)
    best = max(counts.values())
    tops = [lab for lab, count in counts.items() if count == best]
    return sum(lab in right for lab in tops) / len(tops)


def grade(payload, item, package):
    """v7 grading (the program in the fallback pool and, for debate, in the final plurality) plus final_correct."""
    correct = correct_of(item.item_id)
    members, program = payload["stage0_answers"], payload.get("program_answer")
    pool = members + ([program] if program else [])
    kind = KIND[payload["method"]]
    out = {"job": payload["job"], "method": payload["method"], "item_id": item.item_id, "benchmark": item.benchmark,
           "family_id": item.family_id, "split": item.split, "item_date": item.item_date, "seed": payload["seed"],
           "segment": payload["segment"], "original": payload["original"], "sets": sets_of(package, item.benchmark),
           "samples": [{"k": c["k"], "model_key": c["model_key"], "answer": c["answer"], "correct": correct(c["answer"]),
                        "resource_cost_usd": c["resource_cost_usd"], "reused_stage0": c.get("reused_stage0", False),
                        "reused_original": c.get("reused_original", False)} for c in payload["calls"]],
           "new_cost_usd": sum(float(c["cost_usd"]) for c in payload["calls"]),
           "resource_cost_usd": (sum(float(c["resource_cost_usd"]) for c in payload["calls"])
                                 + payload["stage0_cost_usd"] + payload["program_cost_usd"]),
           "program_answer": program, "program_correct": bool(program) and correct(program),
           "reused_from": payload.get("reused_from"), "stage0_correct": [correct(a) for a in members]}
    if kind == "usc":
        chosen = payload.get("chosen_answer") if payload.get("parsed") else majority(pool, item.answer_format)
        out.update({"usc_parsed": bool(payload.get("parsed")), "usc_choice": payload.get("choice"),
                    "usc_answer": chosen, "usc_correct": correct(chosen)})
        out["final_correct"] = float(out["usc_correct"])
    elif kind == "moa":
        call = payload["calls"][0]
        chosen = call["answer"] or majority(pool, item.answer_format)
        out.update({"moa_valid": bool(call["answer"]), "moa_answer": chosen, "moa_correct": correct(chosen),
                    "moa_fallback": not call["answer"], "judge": payload.get("judge")})
        out["final_correct"] = float(out["moa_correct"])
    else:
        for voter in payload.get("fixed_voters", []):       # o3-mini's stage-0 answer (SAT-style team only)
            out["samples"].append({"k": voter["k"], "model_key": voter["model_key"], "answer": voter["answer"],
                                   "correct": correct(voter["answer"]), "resource_cost_usd": 0.0,
                                   "reused_stage0": True, "reused_original": False, "fixed_voter": True})
        out["samples"].sort(key=lambda s: s["k"])
        if program:
            out["samples"].append({"k": len(members), "model_key": "program", "answer": program,
                                   "correct": correct(program), "resource_cost_usd": 0.0, "reused_stage0": True,
                                   "reused_original": False, "program_voter": True})
        out["final_correct"] = float(plurality([s["answer"] for s in out["samples"]],
                                               [s["correct"] for s in out["samples"]], item.answer_format))
    return out


# ----------------------------------------------------------------------------- frozen state
def inherited_state(package):
    """The v4 and v5 runners' frozen state (mathmage protocol digest, prompt hashes, models.yaml, registry, vault,
    extension registry and vault, artifact, primary plan id, policy, baseline templates, runner hashes) must equal
    what their plans froze, budget.yaml aside: the v6/v7 lines changed that file, so V.load_plan and F5.load_plan
    can no longer be used; this check replaces them."""
    out = {}
    for wave, current in (("v4", V.frozen_state(package)), ("v5", F5.frozen_state(package))):
        frozen = {k: v for k, v in plans()[wave]["frozen"][package].items() if k != "budget_sha256"}
        current = {k: v for k, v in current.items() if k != "budget_sha256"}
        if current != frozen:
            changed = sorted(k for k in set(frozen) | set(current) if frozen.get(k) != current.get(k))
            raise ValueError(f"the {wave} frozen state of {package} changed ({', '.join(changed)})")
        out[f"{wave}_frozen_state_sha256"] = digest(current)
    return out


def v7_prompt_state():
    """v7's prompt construction, which v8a must reproduce: its driver is unchanged, and the templates and program
    label used here are the ones plan_v7.json froze (for both of its packages)."""
    templates = {t.id: t.text for t in (V.DEBATE, V.USC, F5.MOA, F5.MOA_QUERY)}
    driver = file_digest(REPO / "scripts" / "v7_parity.py")
    for package7, frozen7 in plans()["v7"]["frozen"].items():
        if frozen7["templates"] != templates or frozen7["program_label"] != PROGRAM_LABEL:
            raise ValueError(f"the baseline templates or program label differ from plan_v7 ({package7})")
        if frozen7["driver_sha256"] != driver:
            raise ValueError("scripts/v7_parity.py differs from the driver plan_v7 froze")
    return {"v7_driver_sha256": driver, "templates": templates, "program_label": PROGRAM_LABEL, "tags": TAGS}


def frozen_state(package):
    members, judge = team_roles(package)
    if judge in RETIRED:
        raise ValueError(f"the frozen judge {judge} is retired")
    revisers = [m for m in members if m not in RETIRED]
    if (package == "lane") != (len(revisers) == len(members)):
        raise ValueError(f"unexpected retired members in {package}: {members}")
    root = Path(paths.__file__).resolve().parents[1]
    return {"package_root": root.relative_to(REPO).as_posix(), "roster": V.ROSTERS[package]["roster"],
            "members": members, "judge": judge, "debate_revisers": revisers, "retired": list(RETIRED),
            "driver_sha256": file_digest(Path(__file__)),
            "guard_sha256": file_digest(REPO / "scripts" / "v8_worker_guarded.py"),
            "grading_child_sha256": file_digest(REPO / "scripts" / "v6_grading_child.py"),
            "v4_runner_sha256": file_digest(REPO / "scripts" / "v4_followup.py"),
            "v5_runner_sha256": file_digest(REPO / "scripts" / "v5_followup.py"),
            "plan_sha256": {label: plan["sha256"] for label, plan in plans().items()},
            **inherited_state(package), **v7_prompt_state(), "line": LINES[package]}


# ----------------------------------------------------------------------------- estimates
def estimate(package):
    """Planning only. Per segment: the original's mean new spend on the units whose program answered (the calls
    of retired models excluded: o3-mini never revises here), times their number and PROMPT_GROWTH. The v7 rule
    (mean over all of the segment's units) is shown beside it."""
    present = programmed_units(package)
    out = {}
    for job in jobs(package):
        parts, total, total_v7 = {}, 0.0, 0.0
        for s in segments(package):
            wave, original = ORIGINALS[package][job["method"]][s["segment"]]
            spend = {u: sum(float(c["cost_usd"]) for c in original_record(package, wave, original, *u)["calls"]
                            if c["model_key"] not in RETIRED) for u in s["units"]}
            with_program = [spend[u] for u in s["units"] if u in present]
            per = float(np.mean(with_program)) * PROMPT_GROWTH if with_program else 0.0
            per_v7 = float(np.mean(list(spend.values()))) * PROMPT_GROWTH
            parts[s["segment"]] = {"units": len(s["units"]), "units_with_program": len(with_program),
                                   "per_call_unit_usd": round(per, 5),
                                   "expected_usd": round(per * len(with_program), 3)}
            total += per * len(with_program)
            total_v7 += per_v7 * len(with_program)
        programmed = sum(p["units_with_program"] for p in parts.values())
        out[job["id"]] = {"units": len(job["units"]), "units_with_program": programmed,
                          "per_call_unit_usd": round(total / programmed, 5) if programmed else 0.0,
                          "expected_usd": round(total, 3), "expected_usd_v7_rule": round(total_v7, 3),
                          "segments": parts}
    return out


def set_sizes(package):
    units = [u for s in segments(package) for u in s["units"]]
    return {name: {"benchmarks": list(benchmarks),
                   "n_units": sum(item_of(u[0]).benchmark in benchmarks for u in units),
                   "n_with_program": sum(item_of(u[0]).benchmark in benchmarks for u in programmed_units(package))}
            for name, benchmarks in SETS[package].items()}


def schedule_of(job_list):
    return [{**{k: v for k, v in j.items() if k != "units"}, "n_units": len(j["units"]),
             "units": [list(u) for u in j["units"]], "units_sha256": digest([list(u) for u in j["units"]])}
            for j in job_list]


# ----------------------------------------------------------------------------- plan
ANALYSIS_PLAN = {
    "primary": [
        "A1 (open roster: three gpt-oss-120b; E2 = AIME 2024 and AIME 2025 x 8 seeds and MATH-500 (100 problems) "
        "x seed 0, 580 units): MathMage-16 at its frozen mu* vs USC + program, MoA + program and debate + program; "
        "Holm across these three contrasts.",
        "A2 (open roster; open MathArena 2025-26 = AIME 2025, HMMT Nov 2025, BRUMO 2025, CMIMC 2025, SMT 2025, AIME "
        "2026 and HMMT Feb 2026 x 8 seeds, 1,968 units): MathMage-16 at mu* vs USC + program, MoA + program and "
        "debate + program; Holm across these three contrasts.",
        "A3 (SAT-style team: o3-mini low, Claude Haiku 4.5, DeepSeek-V3; E1 = AIME 2024, AIME 2025, AIME 2026, HMMT "
        "Feb 2026 and TheoremQA physics, 237 problems, seed 0): MathMage-16 at mu* vs USC + program and MoA + "
        "program; Holm across these two contrasts.",
        "A4 (SAT-style team; SAT MathArena 2025-26 = AIME 2026, HMMT Feb 2026, HMMT Nov 2025, BRUMO 2025, CMIMC 2025 "
        "and SMT 2025, 216 problems, seed 0): MathMage-16 at mu* vs USC + program and MoA + program; Holm across "
        "these two contrasts.",
        "Each contrast: paired macro difference over the set's benchmarks (benchmarks weighted equally), "
        "family-clustered bootstrap 95% CI (2,000 draws; crossed with seeds for the open roster), two-sided "
        "bootstrap p (the v6/v7 estimator, paper/v4_results.contrast). MathMage-16's outcomes are its sealed "
        "records on the same units (program_open/e2, program_v3/e1_primary, program_v4/new_e1_mathmage_{nov,apr}, "
        "program_v4/new_e2_mathmage_{nov,apr}) at the frozen mu*; MathMage is not re-run."],
    "secondary": [
        "B1 (SAT-style team; descriptive, no test): partial debate + program vs MathMage-16 at mu* on E1 and on SAT "
        "MathArena. Caveat: o3-mini was retired (HTTP 404) before this plan, so this is not the published debate "
        "baseline: Claude Haiku 4.5 and DeepSeek-V3 each revise once with the debate + program prompt (they see the "
        "other members' stage-0 solutions, o3-mini's included, and the labelled program); o3-mini does not revise "
        "and its stage-0 answer is a fixed voter; the final plurality is over o3-mini's stage-0 answer, the two "
        "revisions and the program (ties uniform at random). Its program-free reference is the recorded debate with "
        "o3-mini's revision replaced by its stage-0 answer (v4/v5 records; no call).",
        "B2: MathMage-16's maximal run vs each program-augmented baseline on each set (same estimator; "
        "descriptive).",
        "B3: each program-augmented baseline vs its original (v4/v5) on the same units, i.e. the value of showing "
        "the program (same estimator; descriptive); for the partial debate, vs the program-free reference of B1.",
        "B4: each distinct (problem, seed) unit is run once. Units shared by two sets (open roster: AIME 2025 x 8 "
        "seeds, in E2 and open MathArena; SAT-style team: AIME 2026 and HMMT Feb 2026, in E1 and SAT MathArena) "
        "enter each set's contrasts with the same outcome and are counted once per set, as in the paper; a pooled "
        "estimate counts each unit once."],
    "rules": [
        "Units are fixed by this plan: open roster, the 2,308 distinct (problem, seed) units of E2 and open "
        "MathArena; SAT-style team, the 390 distinct problems of E1 and SAT MathArena at seed 0. Sample sizes are "
        "fixed; no optional stopping and no added data after results.",
        "Interim accuracy shown on the progress dashboard while the jobs run is descriptive only; no decision "
        "(stopping, adding units, changing an analysis) depends on it.",
        "Prompts are built exactly as in v7 (scripts/v7_parity.py, whose hash, templates and program label this "
        "plan freezes and checks). The program shown to a baseline is the coder's stage-0 program and its printed "
        "output from the unit's sealed MathMage-16 record, labelled as a program; certificate checks are not shown.",
        "When the program returned no answer, a baseline's inputs equal its original's and the original's sealed "
        "output is reused (no call); for the partial debate, the original debate's Claude Haiku 4.5 and DeepSeek-V3 "
        "revisions and o3-mini's stage-0 answer are reused.",
        "USC + program: the frozen judge (open roster: gpt-oss-120b; SAT-style team: Claude Haiku 4.5) selects "
        "among the members' responses and the program; an unparsed selection falls back to the plurality of the "
        "members' and the program's answers (ties in pool order). MoA + program: the frozen judge aggregates the "
        "members' proposals and the program; an invalid aggregate falls back likewise. Debate + program: every "
        "member (on the SAT-style team, every member but o3-mini) revises once; the program joins the final "
        "plurality (ties uniform at random, the v4 rule) as a participant that does not revise.",
        "o3-mini is never requested: the driver refuses any request to it before cache, ledger or provider access.",
        "Cost per unit = the members' stage-0 calls + the program's call + the baseline's new calls (resource USD); "
        "for the partial debate, o3-mini's stage-0 call is counted and it makes no revision call.",
        "Timing disclosure: this plan is frozen after v7's fresh-set parity results and after MathMage's and the "
        "original baselines' results on these sets were known; no program-augmented baseline outcome on these units "
        "was.",
        "Every job and contrast of this plan is reported whatever its outcome."]}

APPROVAL = ("User request of 2026-11-14, after a mock ARR review: 'Please work on establishing the superiority of "
            "MathMage over all the baselines as much as possible (you may use more problem samples if that would "
            "help for establishing significance of performance delta)', with $35.04 left on OpenRouter; scope: v7's "
            "program-augmented baselines on E1, E2 and both 2025-26 MathArena sets.")


def read_plan():
    plan = json.loads((OUT / PLAN_FILE).read_text(encoding="utf-8"))
    if plan["sha256"] != digest({k: v for k, v in plan.items() if k != "sha256"}):
        raise ValueError("v8a plan hash changed")
    return plan


def load_plan(package):
    """The frozen v8a plan, verified against this package's current state and schedule."""
    plan = read_plan()
    expected, current = plan["frozen"][package], frozen_state(package)
    for key, value in expected.items():
        if current.get(key) != value:
            raise ValueError(f"{key} differs from the frozen v8a plan; the run must not proceed")
    scheduled = {j["id"]: j["units_sha256"] for j in plan["jobs"][package]}
    for job in jobs(package):
        if scheduled.get(job["id"]) != digest([list(u) for u in job["units"]]):
            raise ValueError(f"units of {job['id']} differ from the frozen v8a plan")
    return plan


def package_state(package):
    """The package's frozen state, schedule, sets and estimate, computed in its own process (each binds its copy)."""
    command = [sys.executable, str(Path(__file__)), "state", "--package", package]
    result = subprocess.run(command, cwd=str(REPO), capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return json.loads(result.stdout.strip().splitlines()[-1])


def prereg():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / PLAN_FILE
    if path.exists():
        raise SystemExit(f"{path.name} exists; the v8a plan is frozen")
    states = {p: package_state(p) for p in PACKAGES}
    plan = {"created_at_utc": now(), "mode": "live", "approval": APPROVAL,
            "frozen": {p: s["frozen"] for p, s in states.items()},
            "jobs": {p: schedule_of(s["jobs"]) for p, s in states.items()},
            "sets": {p: s["sets"] for p, s in states.items()},
            "estimates": {p: s["estimate"] for p, s in states.items()},
            "budget": {"soft_stop_usd": SOFT_STOP, "lines": LINES,
                       "spent_before_usd": BudgetLedger().summary()["spent_total"]},
            "analysis_plan": ANALYSIS_PLAN}
    plan["sha256"] = digest(plan)
    atomic_json(path, plan)
    write_prereg_markdown(plan)
    total = sum(j["expected_usd"] for s in plan["estimates"].values() for j in s.values())
    print(json.dumps({"file": path.name, "sha256": plan["sha256"], "estimates": plan["estimates"],
                      "total_usd": round(total, 2)}, indent=1))


def write_prereg_markdown(plan):
    lines = [f"# v8a parity plan (sha256 `{plan['sha256']}`)", "",
             f"Frozen {plan['created_at_utc']} before any v8a call. {plan['approval']}", "",
             "## Jobs, units and planning estimates", "",
             "| Package | Job | Units | Units with a program answer | Expected USD |", "|---|---|---|---|---|"]
    for package, schedule in plan["jobs"].items():
        for job in schedule:
            est = plan["estimates"][package][job["id"]]
            lines.append(f"| {package} | {job['id']} | {job['n_units']} | {est['units_with_program']} | "
                         f"{est['expected_usd']:.2f} |")
    lines += ["", "## Evaluation sets", ""]
    for package, sets in plan["sets"].items():
        lines += [f"- {package} {name}: {s['n_units']} units ({s['n_with_program']} with a program answer); "
                  + ", ".join(s["benchmarks"]) for name, s in sets.items()]
    lines += ["", "Ledger lines: " + ", ".join(f"{k}: {v}" for k, v in plan["budget"]["lines"].items()),
              f"Global soft stop: ${plan['budget']['soft_stop_usd']}; ledger spend before: "
              f"${plan['budget']['spent_before_usd']:.2f}.", ""]
    for section, entries in plan["analysis_plan"].items():
        lines += [f"## {section.capitalize()}", ""] + [f"- {e}" for e in entries] + [""]
    lines += ["## Frozen hashes", ""]
    for package, frozen in plan["frozen"].items():
        lines += [f"- {package} ({frozen['package_root']}; judge {frozen['judge']}; debate revisers "
                  f"{', '.join(frozen['debate_revisers'])}): "
                  + ", ".join(f"{k} `{str(v)[:12]}`" for k, v in frozen.items() if k.endswith("sha256")
                              and not isinstance(v, dict))]
        lines += ["  plans: " + ", ".join(f"{k} `{v[:12]}`" for k, v in frozen["plan_sha256"].items())]
    (OUT / "PLAN_v8a.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- guard and workers
class Guard:
    """Stop on STOP, any provider fault, unreconciled billing or the global soft stop (as in v6/v7), and refuse
    any request to a retired model before anything else."""

    def __init__(self, package):
        self.package, self.ledger = package, BudgetLedger()
        self.attention = OUT / f"provider_attention_{package}.json"
        self.lock = threading.RLock()

    def reason(self):
        if (OUT / "STOP").exists():
            return "STOP requested"
        if self.attention.exists():
            return "provider attention recorded"
        balance = self.ledger.summary()
        if balance["unreconciled_calls"] or balance["spent_total"] + balance["pending_total"] >= SOFT_STOP:
            return "global spending or billing guard"
        return None

    def install(self):
        original, guard = LLMClient.complete, self

        def guarded(client, request):
            refuse_retired(request, guard.attention if client.live else None)
            if client.live:
                why = guard.reason()
                if why:
                    raise BudgetExceeded(f"v8 stopped: {why}")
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
                raise BudgetExceeded("v8 provider health gate; see provider attention file")
            return response
        LLMClient.complete = guarded
        return original


def install_diagnostics():
    """Record the redacted error metadata of failed provider responses (scripts/provider_diagnostics.py)."""
    sys.path.insert(0, str(REPO))
    from scripts.provider_diagnostics import ProviderDiagnostics
    from mathmage.llm.openrouter import OpenRouterSync
    diagnostics = ProviderDiagnostics(OUT, qwen_max_attempts=1)
    original = OpenRouterSync.complete

    def diagnosed(backend, settings, messages, response_format, spec):
        return diagnostics.complete(original, backend, settings, messages, response_format, spec)
    OpenRouterSync.complete = diagnosed
    return OpenRouterSync, original


def process(client, package, job, unit, plan):
    item_id, seed = unit[0], int(unit[1])
    target = job_dir(package, job["id"])
    out = target / "agent" / V.name_of(item_id, seed, "full")
    if out.exists():
        return False
    item = item_of(item_id)
    payload = run_unit(client, package, job, item, seed)
    stopped = [c.get("error") for c in payload["calls"] if (c.get("error") or "").startswith("BudgetExceeded")]
    if stopped:                                     # never keep a unit with a call the guard refused
        raise BudgetExceeded(stopped[0])
    graded = grade(payload, item, package)
    mode = "live" if client.live else "mock"
    atomic_json(out, seal_record(payload, plan_id=job_plan_id(plan, package, job["id"]), mode=mode))
    atomic_json(target / "graded" / out.name, graded)
    return True


def worker(package, index, count):
    plan = load_plan(package)
    guard = Guard(package)
    state = {"package": package, "index": index, "of": count, "pid": os.getpid(), "done": 0, "status": "running",
             "started_at_utc": now()}
    status = OUT / "workers" / f"{package}_{index}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    client = LLMClient(experiment=LINES[package], live=True)
    original = guard.install()
    transport, original_transport = install_diagnostics()
    try:
        for job in jobs(package):
            for unit in job["units"]:
                item_id, seed = unit[0], int(unit[1])
                if V.partition(item_id, seed, count) != index:
                    continue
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
        transport.complete = original_transport
        client.close()


def remaining(package, plan):
    left = 0
    for job in plan["jobs"][package]:
        directory = OUT / package / job["id"] / "graded"
        left += job["n_units"] - (len(list(directory.glob("*.json"))) if directory.exists() else 0)
    return left


def run(package, count):
    """Launch the package's workers (no console windows), wait for them and write a done file when complete."""
    plan = load_plan(package)
    BudgetLedger().line(LINES[package])          # fail fast if the ledger line is missing from budget.yaml
    (OUT / "workers").mkdir(parents=True, exist_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    processes = []
    for index in range(count):
        log = open(OUT / "workers" / f"{package}_{index}.log", "a", encoding="utf-8")
        processes.append(subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__)), "worker", "--package", package, "--index", str(index),
             "--count", str(count)], cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=flags))
    while any(p.poll() is None for p in processes):
        time.sleep(15)
    left = remaining(package, plan)
    result = {"time_utc": now(), "package": package, "plan": plan["sha256"], "remaining_units": left,
              "exit_codes": [p.returncode for p in processes]}
    if left == 0:
        atomic_json(OUT / f"done_{package}.json", result)
    print(json.dumps(result))


def check(package):
    plan = load_plan(package)
    balance = BudgetLedger().summary()
    try:
        line_remaining = BudgetLedger().remaining(LINES[package])
    except BudgetExceeded as exc:                # the line is not yet in budget.yaml
        line_remaining = f"missing: {exc}"
    done = {j["id"]: len(list((job_dir(package, j["id"]) / "graded").glob("*.json")))
            if (job_dir(package, j["id"]) / "graded").exists() else 0 for j in jobs(package)}
    print(json.dumps({"plan": plan["sha256"], "package": package, "line": LINES[package],
                      "remaining_usd": line_remaining, "spent_total": balance["spent_total"],
                      "pending": balance["pending_calls"], "unreconciled": balance["unreconciled_calls"],
                      "done": done, "units": {j["id"]: len(j["units"]) for j in jobs(package)}}, indent=1))


# ----------------------------------------------------------------------------- mock test
class MockSelector(MockBackend):
    """The mock backend, except that a USC selector picks the last listed response (the program, when shown), so
    the selection path that returns the program's answer is exercised, and a debate revision is answered from its
    last turn (the plain mock would see the strategy-card JSON of the stage-0 turn and give no boxed answer)."""

    def complete(self, settings, messages, response_format, spec):
        prompt = "\n".join(m.get("content", "") for m in messages)
        if "Select the most consistent response" in prompt:
            listed = [int(k) for k in re.findall(r"^Response (\d+)\b", prompt, re.M)]
            response, attempts = super().complete(settings, messages, response_format, spec)
            response.text = f"The most consistent response is Response {max(listed) if listed else 0}."
            return response, attempts
        if messages and "These are the solutions to the problem from other agents" in messages[-1].get("content", ""):
            return super().complete(settings, messages[-1:], response_format, spec)
        return super().complete(settings, messages, response_format, spec)


def live_cache_texts(keys):
    """Read-only lookups in the shared live response cache (SQLite immutable mode: no lock, journal or write)."""
    uri = (paths.CACHE / "llm_cache.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        found = {}
        for key in keys:
            row = connection.execute("SELECT response_json FROM responses WHERE namespace='live' AND key=?",
                                     (key,)).fetchone()
            found[key] = json.loads(row[0]).get("text") if row else None
        return found
    finally:
        connection.close()


def identity_check(client, pairs):
    """pairs: [(request, recorded call)]. Whether each request's cache key holds a live response whose text is the
    recorded call's, i.e. the request is byte-identical (prompt, sample tag, seed, settings) to the recorded one."""
    keys = [cache_key(r, resolve(r, client.models.model(r.model_key))) for r, _ in pairs]
    texts = live_cache_texts(keys)
    hits = [texts[k] is not None for k in keys]
    same = [texts[k] is not None and texts[k] == c.get("text") for k, (_, c) in zip(keys, pairs)]
    cached = [c.get("error") in (None, "truncated") for _, c in pairs]    # only error-free responses are cached
    return {"requests": len(pairs), "cache_hits": sum(hits), "same_text": sum(same), "recorded_ok": sum(cached),
            "all_ok_identical": bool(pairs) and all(s for s, ok in zip(same, cached) if ok)}


def mock_units(package):
    """Per segment, the first unit whose program answered and the first whose program did not."""
    present = programmed_units(package)
    picks = {}
    for s in segments(package):
        picks[s["segment"]] = {"program": next((u for u in s["units"] if u in present), None),
                               "no program": next((u for u in s["units"] if u not in present), None)}
    return picks


def check_row(package, job, unit, label, row, judge):
    """Problems with one mock-graded row (empty when it is as designed)."""
    problems = []
    kind = job["kind"]
    if not isinstance(row.get("final_correct"), float) or not 0.0 <= row["final_correct"] <= 1.0:
        problems.append("final_correct missing or out of range")
    for key in ("resource_cost_usd", "new_cost_usd"):
        if not isinstance(row.get(key), (int, float)):
            problems.append(f"{key} missing")
    if label == "program":
        if row["program_answer"] is None or row["reused_from"]:
            problems.append("program unit reused its original")
        if any(s.get("reused_original") for s in row["samples"]):
            problems.append("program unit carries reused samples")
    elif row["program_answer"] is not None or row["reused_from"] != "/".join(
            ORIGINALS[package][job["method"]][segment_of(package, *unit)["segment"]]):
        problems.append("no-program unit did not reuse its original")
    if kind in ("usc", "moa"):
        new = [s for s in row["samples"] if not s.get("fixed_voter") and not s.get("program_voter")]
        if [s["model_key"] for s in new] != [judge]:
            problems.append(f"{kind} samples are not one call by the judge {judge}")
        if kind == "usc" and label == "program" and (row["usc_choice"] != 3
                                                     or row["usc_answer"] != row["program_answer"]):
            problems.append("USC selection of the program (Response 3) did not return the program's answer")
    else:
        keys = [(s["k"], s["model_key"], bool(s.get("fixed_voter")), bool(s.get("program_voter")))
                for s in row["samples"]]
        members = list(team_roles(package)[0])
        expected = [(i, m, m in RETIRED, False) for i, m in enumerate(members)]
        if label == "program":
            expected.append((len(members), "program", False, True))
        if keys != expected:
            problems.append(f"debate voters {keys} != {expected}")
    return problems


def mocktest(package):
    """Every job on the mock backend in a temporary folder (no paid call; nothing in the repository is written):
    for every segment, a unit whose program answered and one whose program did not. Also: no request names a
    retired model, and the refusal fires on one; reused originals reproduce their recorded outcomes; and, against
    the live response cache read-only, (a) a no-program unit's requests rebuilt with the original tags are the
    originals' recorded requests (so a reused original saw the same inputs) and (b, open roster) v8a's requests on
    v7 fresh-set units are v7's recorded requests (identical prompt construction)."""
    global OUT
    tmp = Path(tempfile.mkdtemp(prefix="v8_mock_"))
    OUT = tmp
    plan = {"mode": "mock", "sha256": digest(["v8a-mock", package])}
    members, judge = team_roles(package)
    tally = Counter()
    original_complete = install_refusal(tally)
    client = offline_client(tmp, backend=MockSelector())
    report, failures, reuse_pairs = {}, [], []
    try:
        for job in jobs(package):
            for segment, units in mock_units(package).items():
                for label, unit in units.items():
                    name = f"{job['id']} {segment} ({label})"
                    if unit is None:
                        report[name] = "no such unit in this segment"
                        continue
                    try:
                        process(client, package, job, unit, plan)
                        row = json.loads((job_dir(package, job["id"]) / "graded" / V.name_of(unit[0], unit[1], "full"))
                                         .read_text(encoding="utf-8"))
                        problems = check_row(package, job, unit, label, row, judge)
                        if label == "no program":
                            problems += reuse_problems(package, job, unit, row)
                            reuse_pairs += reuse_identity_pairs(client, package, job, unit)
                        report[name] = {"unit": list(unit), "final_correct": row["final_correct"],
                                        "new_cost_usd": row["new_cost_usd"],
                                        "resource_cost_usd": round(row["resource_cost_usd"], 6),
                                        "reused_from": row["reused_from"], "program_answer": row["program_answer"],
                                        "voters": [(s["k"], s["model_key"], s["answer"]) for s in row["samples"]],
                                        "problems": problems}
                        failures += [f"{name}: {p}" for p in problems]
                    except Exception as exc:  # noqa: BLE001 - report every failing path
                        report[name] = f"FAILED: {type(exc).__name__}: {exc}"
                        failures.append(name)
        report["refusal"] = refusal_check(client, package)
        failures += [f"refusal: {k}" for k, ok in report["refusal"].items() if ok is not True]
        report["identity_reused_originals"] = identity_check(client, reuse_pairs)
        if not report["identity_reused_originals"]["all_ok_identical"]:
            failures.append("a rebuilt original request is not the recorded one")
        if package == "lane":
            report["identity_v7"] = v7_identity(client)
            if not report["identity_v7"]["all_ok_identical"]:
                failures.append("a v8a request on a v7 fresh-set unit is not v7's recorded request")
    finally:
        LLMClient.complete = original_complete
        client.close()
    report["requested_models"] = dict(tally)
    if any(model in tally for model in RETIRED):
        failures.append("a retired model was requested")
    print(json.dumps({"tmp": str(tmp), "package": package, "members": members, "judge": judge,
                      "memo_loaded": GUARD.MEMO_LOADED, "report": report, "failures": failures},
                     indent=1, default=str))
    if failures:
        raise SystemExit(1)


def reuse_problems(package, job, unit, row):
    """A no-program unit must reproduce its original's recorded outcome and cost the original's resource plus the
    program's call. USC/MoA: the original's answer. Debate: the plurality over the original's recorded voters, with
    a retired member's revision replaced by its stage-0 answer (the partial debate's program-free reference)."""
    wave, original_job = ORIGINALS[package][job["method"]][segment_of(package, *unit)["segment"]]
    graded = json.loads((WAVE_ROOTS[wave] / original_job / "graded" / V.name_of(unit[0], unit[1], "full"))
                        .read_text(encoding="utf-8"))
    record = source_record(package, segment_of(package, *unit), *unit)
    problems = []
    if job["kind"] in ("usc", "moa") and row[f"{job['kind']}_answer"] != graded[f"{job['kind']}_answer"]:
        problems.append("reused answer differs from the original's")
    retired_cost = 0.0
    if job["kind"] == "debate":
        members, by_k = team_roles(package)[0], {s["k"]: s for s in graded["samples"]}
        voters = [(by_k[i]["answer"], by_k[i]["correct"]) if m not in RETIRED else
                  (record_answer(record, i), graded["stage0_correct"][i]) for i, m in enumerate(members)]
        reference = plurality([a for a, _ in voters], [c for _, c in voters], item_of(unit[0]).answer_format)
        if abs(reference - row["final_correct"]) > 1e-12:
            problems.append("reused debate outcome differs from the recorded voters' plurality")
        retired_cost = sum(s["resource_cost_usd"] for s in graded["samples"] if s["model_key"] in RETIRED)
    if abs(row["resource_cost_usd"] - (graded["resource_cost_usd"] - retired_cost + program_cost(record))) > 1e-9:
        problems.append("resource cost is not the original's (less retired revisions) plus the program's call")
    return problems


def record_answer(record, member):
    return next((c.get("answer") for c in record["candidates"] if c["id"] == f"s0-{member}"), None)


def reuse_identity_pairs(client, package, job, unit):
    """(request rebuilt without the program and with the original's tag, the original's recorded call)."""
    item_id, seed = unit
    segment = segment_of(package, item_id, seed)
    record = source_record(package, segment, item_id, seed)
    item = item_of(item_id)
    engine, requests, _, _, sols, revisers = unit_inputs(client, package, item, seed, record)
    wave, original_job = ORIGINALS[package][job["method"]][segment["segment"]]
    calls = {c["k"]: c for c in original_record(package, wave, original_job, item_id, seed)["calls"]}
    batch = build_requests(job["kind"], engine, requests, sols, None, ORIGINAL_TAGS[job["kind"]], revisers)
    return [(request, calls[k]) for k, request in batch]


def refusal_check(client, package):
    """A request to the retired model is refused before the client (single and concurrent paths)."""
    item_id, seed = segments(package)[0]["units"][0]
    item = item_of(item_id)
    engine = V.engine_for(client, package, seed)
    requests = V.stage0_requests(engine, item)
    retired = next((r for r in requests if r.model_key in RETIRED), None) or replace(requests[0], model_key=RETIRED[0])
    out = {}
    try:
        client.complete(retired)
        out["single_request_refused"] = False
    except RetiredModelRequested:
        out["single_request_refused"] = True
    except Exception as exc:  # noqa: BLE001 - any other failure is a failed check
        out["single_request_refused"] = f"{type(exc).__name__}: {exc}"
    try:
        V.complete_all(client, [retired])
        out["batch_refused"] = False
    except BudgetExceeded as exc:
        out["batch_refused"] = RETIRED[0] in str(exc)
    except Exception as exc:  # noqa: BLE001
        out["batch_refused"] = f"{type(exc).__name__}: {exc}"
    return out


def v7_identity(client, count=3):
    """Open roster: v8a's request builder applied to v7 fresh-set units with a program must give v7's requests."""
    import pandas as pd
    from mathmage.data.registry import Registry
    fresh = Registry.from_frame(pd.read_parquet(paths.DATA / "registry_v6" / "items.parquet"))
    plan6 = read_plan_file(V.LIVE / "program_v6" / "plan.json", "v6")
    v7 = plans()["v7"]
    pairs = []
    for job7, kind in (("fresh_usc_p", "usc"), ("fresh_moa_p", "moa"), ("fresh_debate_p", "debate")):
        taken = 0
        for path in sorted((V.LIVE / "program_v7" / "lane" / job7 / "agent").glob("*.json")):
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored.get("reused_from"):
                continue
            item_id, seed = stored["item_id"], int(stored["seed"])
            recorded = read_record(path, plan_id=digest([v7["sha256"], "lane", job7]), mode="live",
                                   identity={"item_id": item_id, "seed": seed, "condition": "full"})
            source = read_record(V.LIVE / "program_v6" / "lane" / "fresh_mm" / "agent" / path.name,
                                 plan_id=digest([plan6["sha256"], "lane", "fresh_mm"]), mode=plan6.get("mode", "live"),
                                 identity={"item_id": item_id, "seed": seed, "condition": "full"})
            engine, requests, _, _, sols, revisers = unit_inputs(client, "lane", fresh[item_id], seed, source)
            program = program_of(source)
            batch = build_requests(kind, engine, requests, sols, program.get("text") or "", TAGS[kind], revisers)
            calls = {c["k"]: c for c in recorded["calls"]}
            pairs += [(request, calls[k]) for k, request in batch]
            taken += 1
            if taken == count:
                break
    return identity_check(client, pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prereg", "state", "estimate", "check", "worker", "run", "mocktest"])
    parser.add_argument("--package", default="lane", choices=list(PACKAGES))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        if args.command == "prereg":
            prereg()
        elif args.command == "state":
            print(json.dumps({"frozen": frozen_state(args.package), "jobs": jobs(args.package),
                              "sets": set_sizes(args.package), "estimate": estimate(args.package)}))
        elif args.command == "estimate":
            print(json.dumps({"package": args.package, "line": LINES[args.package], "sets": set_sizes(args.package),
                              "estimate": estimate(args.package)}, indent=1))
        elif args.command == "check":
            check(args.package)
        elif args.command == "mocktest":
            mocktest(args.package)
        elif args.command == "run":
            run(args.package, args.workers)
        else:
            with file_lock(OUT / f".worker_{args.package}_{args.index}.lock"):
                worker(args.package, args.index, args.count)
    finally:
        GUARD.CHILD.shutdown()
        GUARD.PARSE_CHILD.shutdown()


if __name__ == "__main__":
    main()
