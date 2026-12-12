"""v9 wave (user-approved 2026-11-18; $83.88 top-up): literature baselines and a ZPD dynamic-assessment trial.
Design: runs/live_20261018/program_v9/DESIGN.md. (Effort controls and the think-harder action, MathMage-H, were fitted in
phase a and then left out by the user's decision of 2026-11-19, before plan v9b; program_v9/AMENDMENTS.md.)

Both teams of the fourth and fifth waves (package lane = open-weight roster, three gpt-oss-120b; sat26 = the 2026
team, GPT-5-mini low, Claude Haiku 4.5, DeepSeek-V3). Every method starts from the recorded stage-0 state of the
frozen MathMage-16 run of its unit (members' solutions, the coder's program), as every earlier baseline did.

Phase a (plan_v9a.json; the fourth wave's fresh set, development data; fits two artifacts by scripts/v9_fit.py):
  v9a_deep_m, v9a_deep_h  the strongest member re-solves at medium / high reasoning effort with its stage-0 SOLVE
                          prompt (2026 team: GPT-5-mini, seed 0; open roster: gpt-oss-120b, seeds 0-1)
  v9a_cisc                verbal 0-100 confidence of every self-consistency sample (CISC's temperature)
Phase b (plan_v9b.json; the fifth wave, batches b and c, 144 problems; frozen after the phase-a CISC artifact):
  v9b_reconcile_p         ReConcile (Chen et al., 2024): confidence-weighted, grouped-answer discussion, up to two
                          rounds, stopped at consensus; shown the program
  v9b_debate_p3           debate + program, revision rounds 2 and 3, continuing the recorded first revision round
  v9b_xolver_p            Xolver (Hosain et al., 2025), reimplemented: planner, three role agents, a judge-curated
                          shared buffer, one refinement round, episodic memory grown along each chain; shown the
                          program
  v9b_self_refine         Self-Refine (Madaan et al., 2023): feedback and refinement of the strongest member's
                          stage-0 solution, up to four iterations, stopped when the feedback says it is correct
  v9b_dc_cu               Dynamic Cheatsheet, cumulative (Suzgun et al., 2025; official prompts and code-execution
                          loop), one cheatsheet per chain (contest x seed), problems in a fixed order, no labels
  v9b_self_moa            Self-MoA (Li et al., 2025): the strongest model aggregates five of its own samples
  v9b_cisc                CISC (Taubenfeld et al., 2025): verbal confidences of the self-consistency samples
  v9b_pot                 program-of-thought self-consistency (2026 team): four more programs from the coder,
                          executed; the open roster pools the eight seeds' recorded programs (no calls)
  v9b_zpd                 graduated help for the wrong members of mixed states: Z0 a fresh attempt, Z1 the deployed
                          hint (problem and the learner's certificate), Z2 a hint written with the tutor's own
                          solution in view, Z3 a partial worked solution (the tutor's solution without its last steps)

    python scripts/v9_wave.py mocktest --package sat26 [--phase b]   # mock backend, temp folder (no calls)
    python scripts/v9_wave.py pilot --package sat26                  # a few fourth-wave units per method (paid)
    python scripts/v9_wave.py prereg --phase a                       # plan_v9a.json (no calls)
    python scripts/v9_wave.py run --phase a --package lane --workers 4 --threads 4 [--jobs v9a_deep_m,...]
    python scripts/v9_wave.py check --phase b --package sat26
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGES = ("lane", "sat26")
PACKAGE = sys.argv[sys.argv.index("--package") + 1] if "--package" in sys.argv else "lane"
if PACKAGE not in PACKAGES:
    raise SystemExit("--package must be lane or sat26")
PHASE = sys.argv[sys.argv.index("--phase") + 1] if "--phase" in sys.argv else "b"
if PHASE not in ("a", "b"):
    raise SystemExit("--phase must be a or b")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# As in v7/v8: the v6 grading guard binds the package's code copy and grades in a killable child; the frozen v6
# driver is loaded as a library, never run. The grading audit's robust equivalence (paper/grading_audit.py) grades
# every new answer, and its overlay serves the audited rows of the recorded runs.
GUARD = _load("v6_worker_guarded", REPO / "scripts" / "v6_worker_guarded.py")
GUARD.install()
V6 = _load("v6_followup", REPO / "scripts" / "v6_followup.py")
V, F5 = V6.V, V6.F5
sys.path.insert(0, str(REPO / "paper"))
import grading_audit  # noqa: E402

grading_audit.install(GUARD, overlay=True)

import pandas as pd  # noqa: E402

from mathmage import paths  # noqa: E402
from mathmage.config import load_models  # noqa: E402
from mathmage.data.registry import Registry  # noqa: E402
from mathmage.experiments.artifacts import digest, file_digest, read_record, seal_record  # noqa: E402
from mathmage.grading.equiv import cluster, normalize  # noqa: E402
from mathmage.grading.extract import clean_answer  # noqa: E402
from mathmage.grading.vault import AnswerVault  # noqa: E402
from mathmage.llm.client import LLMClient  # noqa: E402
from mathmage.llm.ledger import BudgetExceeded, BudgetLedger  # noqa: E402
from mathmage.llm.locking import file_lock  # noqa: E402
from mathmage.prompts.templates import HINT, HINT_KINDS, SOLVE, SOLVE_SCAFFOLD, Template  # noqa: E402
from mathmage.scaffolds import HINT_LEVELS, structural_audit  # noqa: E402
from mathmage.team.engine import certificate, extract_answer, python_code  # noqa: E402

atomic_json = V6.atomic_json
LIVE = V.LIVE
OUT = LIVE / "program_v9"                         # replaced by a temporary folder in mocktest and the pilot
SOFT_STOP = 230.3                                 # global ledger guard under the $230.8 cap
LINES = {"pilot": {"sat26": "v9_pilot", "lane": "v9_pilot"},
         "fit": {"sat26": "v9_fit_sat", "lane": "v9_fit_open"},
         "effort": {"sat26": "v9_effort_sat", "lane": "v9_effort_open"},
         "base": {"sat26": "v9_base_sat", "lane": "v9_base_open"},
         "zpd": {"sat26": "v9_zpd_sat", "lane": "v9_zpd_open"}}
SEEDS4 = {"sat26": [0], "lane": list(range(8))}     # fourth-wave fresh set (as recorded)
SEEDS5 = {"sat26": [0], "lane": list(range(8))}     # fifth wave (as recorded)
FIT_SEEDS = {"sat26": [0], "lane": [0, 1]}          # deep re-solves on the fourth wave (fitting only)
XOLVER_SEEDS = {"sat26": [0], "lane": list(range(8))}  # every recorded seed (the pilot put its cost at ~0.3c/unit)
PROGRAM_LABEL = "a program written for this problem, with its printed output"   # v7's label, unchanged
STRONGEST = {"sat26": "gpt-5-mini-low", "lane": "gpt-oss-120b-low"}
DEEP_KEYS = {"sat26": {"medium": "gpt-5-mini-medium", "high": "gpt-5-mini-high"},
             "lane": {"medium": "gpt-oss-120b-medium", "high": "gpt-oss-120b-high"}}
RECONCILE_ROUNDS = 2
XOLVER_M, XOLVER_DRAFT, XOLVER_K, XOLVER_EXEMPLAR_CHARS = 3, 5, 3, 4000
SELF_REFINE_MAX = 4
SC_K = 5
DC_EMPTY = "(empty)"


def now():
    return datetime.now(timezone.utc).isoformat()


# ----------------------------------------------------------------------------- the effort controls' model keys
def extended_models():
    """The package's frozen models.yaml plus the effort controls' keys (a client-side copy: configs/models.yaml is
    hashed by the frozen plans and is not edited; the engines keep loading the frozen file)."""
    ext = load_models().model_copy(deep=True)
    if PACKAGE == "sat26":
        low = ext.models["gpt-5-mini-low"]
        for effort, max_tokens, expected in (("medium", 48000, 7000), ("high", 64000, 14000)):
            key = f"gpt-5-mini-{effort}"
            ext.models[key] = low.model_copy(deep=True, update={
                "key": key, "reasoning": {"effort": effort}, "max_tokens": max_tokens,
                "expected_out_tokens": {"olympiad": expected, "short": 800},
                "role_notes": f"v9 effort control: GPT-5-mini at {effort} reasoning effort (same slug and price)"})
    else:
        medium = ext.models["gpt-oss-120b-medium"]
        ext.models["gpt-oss-120b-high"] = medium.model_copy(deep=True, update={
            "key": "gpt-oss-120b-high", "reasoning": {"effort": "high"}, "max_tokens": 64000,
            "expected_out_tokens": {"olympiad": 20000, "short": 2000},
            "role_notes": "v9 effort control: gpt-oss-120b at high reasoning effort (same weights, host and price)"})
    return ext


EXT = extended_models()
EXT_KEYS = sorted(set(EXT.models) - set(load_models().models))


def make_client(line, live=True, **kw):
    return LLMClient(experiment=line, live=live, models=EXT, **kw)


# ----------------------------------------------------------------------------- registries (waves 4 and 5)
REG8, REG8C = paths.DATA / "registry_v8", paths.DATA / "registry_v8c"
_REG = {}


def _reg(path):
    if path not in _REG:
        items = pd.read_parquet(path / "items.parquet")
        _REG[path] = (Registry.from_frame(items), AnswerVault(pd.read_parquet(path / "answers.parquet")))
    return _REG[path]


def batch_of(item_id):
    if item_id in _reg(REG8)[0]:
        return "b"
    if item_id in _reg(REG8C)[0]:
        return "c"
    if item_id in V6.v6_registry():
        return "4"
    return None


_item_of, _vault_for = V6.item_of, V6.vault_for


def item_of(item_id):
    b = batch_of(item_id)
    return _reg(REG8 if b == "b" else REG8C)[0][item_id] if b in ("b", "c") else _item_of(item_id)


def vault_for(item_id):
    b = batch_of(item_id)
    return _reg(REG8 if b == "b" else REG8C)[1] if b in ("b", "c") else _vault_for(item_id)


V6.item_of, V6.vault_for = item_of, vault_for     # V6.correct_of and V6.restored now see the fifth wave


def wave4_items():
    return sorted(it.item_id for it in V6.v6_registry().all())


def wave5_items():
    return sorted([it.item_id for it in _reg(REG8)[0].all()] + [it.item_id for it in _reg(REG8C)[0].all()])


# ----------------------------------------------------------------------------- recorded runs
_PLANS = {}


def plan_json(path):
    if path not in _PLANS:
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan["sha256"] != digest({k: v for k, v in plan.items() if k != "sha256"}):
            raise ValueError(f"{path.name}: plan hash changed")
        _PLANS[path] = plan
    return _PLANS[path]


def source(package, kind, item_id):
    """(folder, plan_id, mode) of the recorded job ``kind`` (mm = MathMage-16 maximal run with stage 0, debate_p =
    debate + program, first revision round, sc_best = the strongest member's SC@5) of item_id's wave."""
    b = batch_of(item_id)
    if b in ("b", "c"):
        plan = plan_json(LIVE / "program_v8" / f"plan_v8{b}.json")
        job = f"v8{b}_" + {"mm": "fresh_mm", "debate_p": "debate_p", "sc_best": "sc_best"}[kind]
        return LIVE / "program_v8" / package / job, digest([plan["sha256"], package, job]), plan.get("mode", "live")
    if b == "4":
        if kind == "debate_p":
            plan = plan_json(LIVE / "program_v7" / "plan_v7.json")
            job = "fresh_debate_p"
            return LIVE / "program_v7" / package / job, digest([plan["sha256"], package, job]), plan.get("mode", "live")
        plan = plan_json(LIVE / "program_v6" / V6.PLAN_FILES[package])
        job = {"mm": "fresh_mm", "sc_best": "fresh_sc_best"}[kind]
        return LIVE / "program_v6" / package / job, digest([plan["sha256"], package, job]), plan.get("mode", "live")
    raise KeyError(f"{item_id} is in neither the fourth nor the fifth wave")


def record(package, kind, item_id, seed):
    folder, plan_id, mode = source(package, kind, item_id)
    return read_record(folder / "agent" / V.name_of(item_id, seed, "full"), plan_id=plan_id, mode=mode,
                       identity={"item_id": item_id, "seed": seed, "condition": "full"})


def usable(c):
    return bool(c) and c.get("valid", True) and not c.get("error") and c.get("answer") is not None


def stage0(rec, n):
    """Members' stage-0 (text, usable answer or None)."""
    cands = {c["id"]: c for c in rec["candidates"]}
    texts = [cands.get(f"s0-{i}", {}).get("text") or "(no solution)" for i in range(n)]
    answers = [cands[f"s0-{i}"]["answer"] if usable(cands.get(f"s0-{i}")) else None for i in range(n)]
    return texts, answers


def program_of(rec):
    c = next((c for c in rec["candidates"] if c["id"] == "s0-tool"), None)
    return c if c is not None and c.get("valid", True) and c.get("answer") is not None else None


def program_cost(rec):
    return sum(float(c.get("resource_cost_usd") or 0) for c in rec["meta"]["calls"] if c.get("phase") == "verify_forward")


def stage0_cost(rec, n):
    return sum(V6.stage0_cost(rec, i) for i in range(n))


def pooled_samples(package, item_id):
    """Every seed's stage-0 member solutions of one problem (the open roster's pooled self-consistency samples)."""
    out = []
    for s in SEEDS4[package] if batch_of(item_id) == "4" else SEEDS5[package]:
        rec = record(package, "mm", item_id, s)
        texts, answers = stage0(rec, 3)
        for i in range(3):
            out.append({"seed": s, "member": i, "text": texts[i], "answer": answers[i],
                        "cost": V6.stage0_cost(rec, i)})
    return out


def sc_samples(package, item_id, seed):
    """The strongest member's five self-consistency samples: 2026 team, its recorded SC@5 (the first is the stage-0
    solve); open roster, five of the problem's pooled stage-0 samples drawn by hash (the pooled estimator averages
    over subsets; Self-MoA needs one)."""
    if package == "sat26":
        rec = record(package, "sc_best", item_id, seed)
        return [{"k": c["k"], "text": c.get("text") or "", "answer": c.get("answer") if c.get("valid", True) else None,
                 "cost": float(c.get("resource_cost_usd") or 0)} for c in sorted(rec["calls"], key=lambda c: c["k"])]
    pool = pooled_samples(package, item_id)
    order = sorted(range(len(pool)), key=lambda j: digest([item_id, seed, "self_moa", j]))[:SC_K]
    return [{"k": k, **pool[j]} for k, j in enumerate(sorted(order))]


# ----------------------------------------------------------------------------- templates (new in v9)
RC_CONF = Template("reconcile_conf.v1", (
    "Evaluate your confidence level (between 0.0 and 1.0) to indicate the possibility of your answer above being "
    "right. Reply with only the number."))
RC_DISCUSS = Template("reconcile_discuss.v1", (
    "Carefully review the following solutions from other agents as additional information, and provide your own "
    "answer and step-by-step reasoning to the question. Clearly states that which pointview do you agree or disagree "
    "and why.\n\n{groups}\n\nReason step by step, then give the final answer as \\boxed{{...}}.\n{format_instruction}\n"
    "On the last line, evaluate your confidence level (between 0.0 and 1.0) to indicate the possibility of your "
    "answer being right, in the form: Confidence: <number>\n\nProblem:\n{problem}\n"))
XV_PLAN = Template("xolver_plan.v1", (
    "You are the planner of a team of expert agents who will solve the math problem below together. First propose "
    "{draft} distinct expert roles that could help with this problem, one per line. Then select the {m} roles that "
    "are most useful for it. End with one line of the form\nSELECTED: <role 1> | <role 2> | <role 3>\n\n"
    "Problem:\n{problem}\n"))
XV_AGENT = Template("xolver_agent.v1", (
    "You are a {role}. Your task is to solve a math problem.\n\n{exemplars}{program}"
    "Solve the problem below. Reason step by step, then give the final answer as \\boxed{{...}}.\n"
    "{format_instruction}\n\nProblem:\n{problem}\n"))
XV_JUDGE = Template("xolver_judge.v1", (
    "You are a strict judge of solutions to math problems. Check the solution below step by step: every step, every "
    "computation and the final answer. Briefly explain your verdict, then end with one line of the form\n"
    "SCORE: 1   (the solution and its final answer are correct)\nor\nSCORE: 0   (otherwise)\n\n"
    "Problem:\n{problem}\n\nSolution:\n{solution}\n"))
XV_REFINE = Template("xolver_refine.v1", (
    "You are a {role}. Your task is to solve a math problem.\n\nYour previous solution:\n{own}\n\n"
    "The team's current best solutions, with the judge's scores and comments:\n\n{buffer}\n\n"
    "Using these as additional information, write an improved solution. Reason step by step, then give the final "
    "answer as \\boxed{{...}}.\n{format_instruction}\n\nProblem:\n{problem}\n"))
SR_FEEDBACK = Template("self_refine_feedback.v1", (
    "There may be an error in the solution below. To find it, go through the solution step by step and check whether "
    "everything looks good: for each step, say whether it looks good or what is wrong with it. If every step is "
    "correct and the final answer follows, end your feedback with the sentence: it is correct.\n\n"
    "Problem:\n{problem}\n\nSolution:\n{solution}\n"))
SR_REFINE = Template("self_refine_refine.v1", (
    "Here is a solution to the problem below, and feedback on it.\n\nProblem:\n{problem}\n\nSolution:\n{solution}\n\n"
    "Feedback:\n{feedback}\n\nUsing the feedback, rewrite the solution, fixing every error it identifies. Reason step "
    "by step, then give the final answer as \\boxed{{...}}.\n{format_instruction}\n"))
CISC_CONF = Template("cisc_conf.v1", (
    "Now I will rate my confidence in the proposed answer on a scale of 0-100. Reply with only one line:\n"
    "Proposed confidence: (<number>)"))
HINT_INFORMED = Template("hint_informed.v1", (
    "You solved the problem below; your solution is shown. A teammate attempted the problem and their answer could "
    "not be verified. Write ONE {hint_kind} that would help them make progress. Do not state, guess, or compute the "
    "final answer or any quantity from which it follows in one step. Keep it under 120 words.\n\n"
    "Problem:\n{problem}\n\nYour solution:\n{solution}\n\nTeammate's attempt (certificate only):\n{attempt}\n"))
WORKED_PARTIAL = Template("worked_partial.v1", (
    "You solved the problem below; your solution is shown. A teammate attempted the problem and their answer could "
    "not be verified. Rewrite your solution for them as a partial worked solution: keep the setup and the key steps, "
    "in order, and stop before the last steps. Do not state, guess, or compute the final answer or any quantity from "
    "which it follows in one step, and do not include code. Keep it under 250 words.\n\n"
    "Problem:\n{problem}\n\nYour solution:\n{solution}\n"))

# Dynamic Cheatsheet's official prompts (github.com/suzgunmirac/dynamic-cheatsheet, prompts/generator_prompt.txt and
# prompts/curator_prompt_for_dc_cumulative.txt; MIT License, Copyright (c) 2025 Mirac Suzgun), verbatim.
DC_DIR = REPO / "scripts" / "v9_prompts"
DC_GENERATOR = (DC_DIR / "dc_generator_prompt.txt").read_text(encoding="utf-8")
DC_CURATOR = (DC_DIR / "dc_curator_prompt_cumulative.txt").read_text(encoding="utf-8")
DC_IDS = {"generator": f"dc_generator#{digest(DC_GENERATOR)[:6]}", "curator": f"dc_curator_cu#{digest(DC_CURATOR)[:6]}"}
NEW_TEMPLATES = (RC_CONF, RC_DISCUSS, XV_PLAN, XV_AGENT, XV_JUDGE, XV_REFINE, SR_FEEDBACK, SR_REFINE, CISC_CONF,
                 HINT_INFORMED, WORKED_PARTIAL)


# ----------------------------------------------------------------------------- shared helpers
def entry(request, response, item, k, **extra):
    e = V.call_entry(request, response, item, k=k)
    e.update(extra)
    return e


def refused(calls):
    stopped = [c.get("error") for c in calls if (c.get("error") or "").startswith("BudgetExceeded")]
    if stopped:                                       # never keep a unit with a call the guard refused
        raise BudgetExceeded(stopped[0])


def setup(client, package, item, seed):
    engine = V6.engine_for(client, package, seed)
    requests = V.stage0_requests(engine, item)
    return engine, requests, list(engine.members)


def strongest_index(engine, package):
    return engine.members.index(STRONGEST[package])


def require_stage0_match(client, request):
    """The rebuilt stage-0 request is the recorded call exactly (an exact cache hit), so a variant of it carries the
    recorded prompt; the mock backend has no recorded calls."""
    if client.live and V.cached(client, request) is None:
        raise RuntimeError(f"stage-0 request {request.sample_tag} is not an exact cache hit; refusing to proceed")


def base_payload(job, item, seed, members, **extra):
    return {"job": job["id"], "method": job["method"], "item_id": item.item_id, "seed": seed, "condition": "full",
            "members": members, **extra}


def parse_number(text, lo, hi, pattern=None):
    text = text or ""
    if pattern:
        m = re.search(pattern, text, re.I)
        if m:
            value = float(m.group(1))
            return value if lo <= value <= hi else None
    for m in reversed(list(re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", text))):
        value = float(m.group(1))
        if lo <= value <= hi:
            return value
    return None


def parse_conf01(text, labelled=False):
    """A confidence in [0, 1]; a percentage (e.g. '85%' or 85) is read as a fraction."""
    text = text or ""
    if labelled:
        found = re.findall(r"Confidence\s*(?:level)?\s*[:=]\s*\**\s*(\d+(?:\.\d+)?|\.\d+)\s*(%?)", text, re.I)
        if not found:
            return None
        raw, pct = found[-1]
    else:
        found = re.findall(r"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)\s*(%?)", text)
        if not found:
            return None
        raw, pct = found[-1]
    value = float(raw)
    if pct or 1.0 < value <= 100.0:
        value /= 100.0
    return value if 0.0 <= value <= 1.0 else None


def plurality(answers, correct, fmt, weights=None):
    """Expected correctness of a (weighted) plurality, ties broken uniformly at random."""
    index = [i for i in range(len(answers)) if answers[i]]
    if not index:
        return 0.0
    labels = cluster([answers[i] for i in index], fmt)
    right = {lab for i, lab in zip(index, labels) if correct[i]}
    score = Counter()
    for i, lab in zip(index, labels):
        score[lab] += 1.0 if weights is None else float(weights[i])
    best = max(score.values())
    tops = [lab for lab, v in score.items() if abs(v - best) <= 1e-12]
    return sum(lab in right for lab in tops) / len(tops)


# ----------------------------------------------------------------------------- effort controls (deep re-solves)
def run_deep(client, package, job, item, seed, ctx):
    engine, requests, members = setup(client, package, item, seed)
    member = strongest_index(engine, package)
    require_stage0_match(client, requests[member])
    key = DEEP_KEYS[package][job["effort"]]
    request = V.variant(requests[member], f"deep:{job['effort']}", model_key=key, role=f"deep={job['effort']}")
    response = client.complete(request)
    return base_payload(job, item, seed, members, model=key, effort=job["effort"], member=member,
                        calls=[entry(request, response, item, 0)])


def grade_deep(payload, item, correct):
    call = payload["calls"][0]
    return {"final_answer": call["answer"], "final_correct": float(correct(call["answer"])),
            "truncated": call.get("error") == "truncated", "tokens_out": call.get("tokens_out"),
            "tokens_reasoning": call.get("tokens_reasoning"), "latency_s": call.get("latency_s"),
            "resource_cost_usd": float(call["resource_cost_usd"])}


# ----------------------------------------------------------------------------- CISC confidences
def run_cisc(client, package, job, item, seed, ctx):
    """Verbal 0-100 confidence of each self-consistency sample, asked in a follow-up turn after the sample (the
    sample's own prompt and text in context; reasoning models take no assistant prefill)."""
    engine, requests, members = setup(client, package, item, seed)
    if package == "sat26":
        member = strongest_index(engine, package)
        samples = [{**s, "member": member} for s in sc_samples(package, item.item_id, seed)]
    else:                                              # this seed's three stage-0 samples (pooled across seeds later)
        texts, answers = stage0(record(package, "mm", item.item_id, seed), len(members))
        samples = [{"k": i, "member": i, "text": texts[i], "answer": answers[i]} for i in range(len(members))]
    batch, index = [], []
    for s in samples:
        if not s["answer"]:
            continue                                   # no answer, no vote: its confidence is never used
        base = requests[s["member"]]
        messages = [base.messages[0], {"role": "assistant", "content": s["text"]},
                    {"role": "user", "content": CISC_CONF.render()}]
        batch.append(V.variant(base, f"cisc:k={s['k']}", messages=messages, template_id=CISC_CONF.id,
                               role=f"confidence={s['k']}"))
        index.append(s["k"])
    calls = []
    for k, (request, response) in zip(index, zip(batch, V.complete_all(client, batch))):
        conf = parse_number(response.text, 0, 100, r"Proposed confidence:\s*\(?\s*(\d+(?:\.\d+)?)")
        calls.append(entry(request, response, item, k, confidence=conf))
    return base_payload(job, item, seed, members, samples=[{k: s[k] for k in ("k", "member", "answer")} for s in samples],
                        calls=calls)


def grade_cisc(payload, item, correct):
    conf = {c["k"]: c.get("confidence") for c in payload["calls"]}
    rows = [{"k": s["k"], "member": s["member"], "answer": s["answer"], "correct": correct(s["answer"]),
             "confidence": conf.get(s["k"])} for s in payload["samples"]]
    return {"samples": rows, "parsed": sum(r["confidence"] is not None for r in rows if r["answer"]),
            "resource_cost_usd": sum(float(c["resource_cost_usd"]) for c in payload["calls"])}


# ----------------------------------------------------------------------------- ReConcile
def f_recalibrate(p):
    """ReConcile's confidence recalibration (Chen et al., 2024)."""
    if p is None:
        return 0.1
    if p >= 1.0:
        return 1.0
    if p >= 0.9:
        return 0.8
    if p >= 0.8:
        return 0.5
    if p > 0.6:
        return 0.3
    return 0.1


def _unanimous(answers, fmt):
    used = [a for a in answers if a]
    return len(used) == len(answers) and len(set(cluster(used, fmt))) == 1


def _groups(state, exclude, fmt):
    """ReConcile's grouped answers of the other agents: one representative explanation per answer group."""
    idx = [j for j in range(len(state["answers"])) if j != exclude and state["answers"][j]]
    if not idx:
        return "(The other agents gave no answer.)"
    labels = cluster([state["answers"][j] for j in idx], fmt)
    blocks, seen = [], {}
    for j, lab in zip(idx, labels):
        seen.setdefault(lab, []).append(j)
    for lab, js in seen.items():
        rep = js[0]
        conf = state["conf"][rep]
        ctext = f"{conf:.2f}" if conf is not None else "not stated"
        blocks.append(f"There are {len(js)} agents think the answer is {state['answers'][rep]}. One agent solution: "
                      f"I think the answer is {state['answers'][rep]} because {state['texts'][rep]} "
                      f"My confidence level is {ctext}.")
    return "\n\n".join(blocks)


def run_reconcile(client, package, job, item, seed, ctx):
    engine, requests, members = setup(client, package, item, seed)
    n, fmt = len(members), item.answer_format
    rec = record(package, "mm", item.item_id, seed)
    texts, answers = stage0(rec, n)
    program = program_of(rec)
    ptext = (program.get("text") or "") if program else ""
    states = [{"answers": answers, "texts": texts, "conf": [None] * n}]
    calls = []
    if not _unanimous(answers, fmt):
        batch = [V.variant(requests[i], "reconcile:conf0",
                           messages=[requests[i].messages[0], {"role": "assistant", "content": texts[i]},
                                     {"role": "user", "content": RC_CONF.render()}],
                           template_id=RC_CONF.id, role=f"member={i}") for i in range(n)]
        for i, (request, response) in enumerate(zip(batch, V.complete_all(client, batch))):
            conf = parse_conf01(response.text)
            calls.append(entry(request, response, item, i, round=0, confidence=conf))
            states[0]["conf"][i] = conf
        for r in range(1, RECONCILE_ROUNDS + 1):
            prev, batch = states[-1], []
            for i in range(n):
                groups = _groups(prev, i, fmt)
                if program:
                    groups += f"\n\nOne more solution, {PROGRAM_LABEL}:\n{ptext}"
                messages = [requests[i].messages[0], {"role": "assistant", "content": prev["texts"][i]},
                            {"role": "user", "content": RC_DISCUSS.render(
                                groups=groups, problem=engine.item.problem,
                                format_instruction=engine.item.format_instruction)}]
                batch.append(V.variant(requests[i], f"reconcile+program:r{r}" if program else f"reconcile:r{r}",
                                       messages=messages, template_id=RC_DISCUSS.id, role=f"member={i}"))
            new = {"answers": [], "texts": [], "conf": []}
            for i, (request, response) in enumerate(zip(batch, V.complete_all(client, batch))):
                conf = parse_conf01((response.text or "")[-600:], labelled=True)
                e = entry(request, response, item, i, round=r, confidence=conf)
                calls.append(e)
                new["answers"].append(e["answer"] if e["valid"] else None)
                new["texts"].append(response.text if e["valid"] and response.text else prev["texts"][i])
                new["conf"].append(conf)
            states.append(new)
            if _unanimous(new["answers"], fmt):
                break
    return base_payload(job, item, seed, members, calls=calls,
                        rounds=[{"answers": s["answers"], "conf": s["conf"]} for s in states],
                        stage0_answers=answers, stage0_cost_usd=stage0_cost(rec, n),
                        program_answer=program["answer"] if program else None,
                        program_cost_usd=program_cost(rec) if program else 0.0, program_shown=bool(program))


def grade_reconcile(payload, item, correct):
    last = payload["rounds"][-1]
    answers = list(last["answers"])
    weights = [f_recalibrate(c) for c in last["conf"]]
    if len(payload["rounds"]) == 1:                    # unanimous at round 0: the consensus answer
        weights = [1.0] * len(answers)
    if not any(answers):                               # nobody answered in the last round: the round before
        for state in reversed(payload["rounds"][:-1]):
            if any(state["answers"]):
                answers, weights = list(state["answers"]), [f_recalibrate(c) for c in state["conf"]]
                break
    corr = [correct(a) for a in answers]
    fc = plurality(answers, corr, item.answer_format, weights)
    # secondary (descriptive): the program joins the vote with the largest recalibrated weight of the agents
    prog = payload.get("program_answer")
    fc_prog = plurality(answers + [prog], corr + [correct(prog)], item.answer_format,
                        weights + [max(weights) if weights else 1.0]) if prog else fc
    return {"rounds_run": len(payload["rounds"]) - 1, "final_answers": answers, "weights": weights,
            "final_correct": fc, "final_correct_program_votes": fc_prog,
            "program_answer": prog, "program_correct": bool(prog) and correct(prog),
            "stage0_correct": [correct(a) for a in payload["stage0_answers"]],
            "resource_cost_usd": (sum(float(c["resource_cost_usd"]) for c in payload["calls"])
                                  + payload["stage0_cost_usd"] + payload["program_cost_usd"])}


# ----------------------------------------------------------------------------- multi-round debate + program
def run_debate3(client, package, job, item, seed, ctx):
    """Revision rounds 2 and 3 of debate + program: each round shows a member its own latest solution and its
    teammates' latest solutions (and the program), with v7's debate prompt, continuing the recorded first round."""
    engine, requests, members = setup(client, package, item, seed)
    n = len(members)
    rec = record(package, "mm", item.item_id, seed)
    dp = record(package, "debate_p", item.item_id, seed)
    texts, answers0 = stage0(rec, n)
    program = program_of(rec)
    ptext = (program.get("text") or "") if program else ""
    first = {int(c["k"]): c for c in dp["calls"]}
    latest = [first[i]["text"] if first.get(i, {}).get("valid") and first[i].get("text") else texts[i]
              for i in range(n)]
    rounds = [{"round": 1, "answers": [first[i]["answer"] if first.get(i, {}).get("valid") else None for i in range(n)],
               "recorded": True}]
    calls = []
    for r in (2, 3):
        batch = []
        for i, request in enumerate(requests):
            others = "\n\n".join(f"One agent solution:\n```\n{latest[j]}\n```" for j in range(n) if j != i)
            if program:
                others += f"\n\nOne more solution, {PROGRAM_LABEL}:\n{ptext}"
            messages = [request.messages[0], {"role": "assistant", "content": latest[i]},
                        {"role": "user", "content": V.DEBATE.render(others=others, problem=engine.item.problem,
                                                                    format_instruction=engine.item.format_instruction)}]
            batch.append(V.variant(request, f"debate+program:r{r + 1}" if program else f"debate:r{r + 1}",
                                   messages=messages, template_id=V.DEBATE.id, role=f"member={i}"))
        answers = []
        for i, (request, response) in enumerate(zip(batch, V.complete_all(client, batch))):
            e = entry(request, response, item, i, round=r)
            calls.append(e)
            answers.append(e["answer"] if e["valid"] else None)
            if e["valid"] and response.text:
                latest[i] = response.text
        rounds.append({"round": r, "answers": answers, "recorded": False})
    first_cost = sum(float(c.get("resource_cost_usd") or 0) for c in dp["calls"])
    return base_payload(job, item, seed, members, calls=calls, rounds=rounds, stage0_answers=answers0,
                        stage0_cost_usd=stage0_cost(rec, n), first_round_cost_usd=first_cost,
                        program_answer=program["answer"] if program else None,
                        program_cost_usd=program_cost(rec) if program else 0.0, program_shown=bool(program))


def grade_debate3(payload, item, correct):
    prog = payload.get("program_answer")
    base = payload["stage0_cost_usd"] + payload["program_cost_usd"] + payload["first_round_cost_usd"]
    out = {"program_answer": prog, "program_correct": bool(prog) and correct(prog),
           "stage0_correct": [correct(a) for a in payload["stage0_answers"]], "by_rounds": {}}
    cost = base
    for state in payload["rounds"]:
        if not state["recorded"]:
            cost += sum(float(c["resource_cost_usd"]) for c in payload["calls"] if c.get("round") == state["round"])
        answers = list(state["answers"]) + ([prog] if prog else [])
        out["by_rounds"][str(state["round"])] = {
            "answers": state["answers"], "correct": [correct(a) for a in state["answers"]],
            "final_correct": plurality(answers, [correct(a) for a in answers], item.answer_format),
            "resource_cost_usd": cost}
    out["final_correct"] = out["by_rounds"]["3"]["final_correct"]
    out["resource_cost_usd"] = out["by_rounds"]["3"]["resource_cost_usd"]
    return out


# ----------------------------------------------------------------------------- Xolver (reimplemented)
_WORD = re.compile(r"[a-z0-9]+")


def bm25_top(memory, query, k, k1=1.5, b=0.75):
    """Okapi BM25 over the memory's problem statements (the episodic memory's retriever)."""
    if not memory:
        return []
    docs = [_WORD.findall(m["problem"].lower()) for m in memory]
    q = _WORD.findall(query.lower())
    N, avg = len(docs), sum(len(d) for d in docs) / len(docs)
    df = Counter(t for d in docs for t in set(d))
    scores = []
    for j, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in set(q):
            if t not in tf:
                continue
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        scores.append((s, -j))
    order = sorted(range(N), key=lambda j: scores[j], reverse=True)
    return [memory[j] for j in order[:k] if scores[j][0] > 0]


def _roles(text):
    m = re.findall(r"SELECTED:\s*(.+)", text or "", re.I)
    if not m:
        return None
    roles = [r.strip(" .*`\"'") for r in m[-1].split("|") if r.strip(" .*`\"'")]
    return roles[:XOLVER_M] if len(roles) >= XOLVER_M else None


DEFAULT_ROLES = ["mathematician", "careful verifier who checks every computation", "creative problem solver"]


def _buffer_text(buffer):
    return "\n\n".join(f"Solution {j + 1} (judge score {e['score']}; judge: {e['judge_comment']})\n{e['text']}"
                       for j, e in enumerate(buffer))


def _top(entries):
    return sorted(entries, key=lambda e: (-e["score"], -e["round"], e["agent"]))[:XOLVER_M]


def run_xolver(client, package, job, item, seed, ctx):
    engine, requests, members = setup(client, package, item, seed)
    n = len(members)
    judge = engine._judge_model()
    rec = record(package, "mm", item.item_id, seed)
    program = program_of(rec)
    ptext = (program.get("text") or "") if program else ""
    calls = []
    plan_request = V.variant(requests[0], "xolver:plan", messages=[{"role": "user", "content": XV_PLAN.render(
        draft=str(XOLVER_DRAFT), m=str(XOLVER_M), problem=engine.item.problem)}], template_id=XV_PLAN.id,
        model_key=judge, role="planner")
    plan_response = client.complete(plan_request)
    calls.append(entry(plan_request, plan_response, item, 0, step="plan"))
    refused(calls)
    roles = _roles(plan_response.text) or DEFAULT_ROLES
    retrieved = bm25_top(ctx["memory"], engine.item.problem, XOLVER_K)
    exemplars = ""
    if retrieved:
        exemplars = "Solved problems from your memory that may be relevant:\n\n" + "\n\n".join(
            f"Problem: {m['problem']}\nSolution: {m['solution'][:XOLVER_EXEMPLAR_CHARS]}" for m in retrieved) + "\n\n"
    shown = f"Here is {PROGRAM_LABEL}; it may be wrong:\n{ptext}\n\n" if program else ""
    entries = []

    def judge_round(new, r):
        batch, todo = [], []
        for e in new:
            if not e["answer"]:
                e.update(score=0, judge_comment="no final answer")
                continue
            batch.append(V.variant(requests[0], f"xolver:judge:r{r}:m{e['agent']}", messages=[{"role": "user",
                         "content": XV_JUDGE.render(problem=engine.item.problem, solution=e["text"])}],
                         template_id=XV_JUDGE.id, model_key=judge, role=f"judge=r{r}:m{e['agent']}"))
            todo.append(e)
        for e, (request, response) in zip(todo, zip(batch, V.complete_all(client, batch))):
            m = re.findall(r"SCORE:\s*([01])", response.text or "")
            e["score"] = int(m[-1]) if m and response.ok else 0
            comment = (response.text or "").strip().splitlines()
            e["judge_comment"] = " ".join(comment[-6:-1])[:600] if len(comment) > 1 else ""
            calls.append(entry(request, response, item, e["agent"], step=f"judge_r{r}", score=e["score"]))

    for r in (0, 1):
        batch = []
        for i in range(n):
            if r == 0:
                content = XV_AGENT.render(role=roles[i], exemplars=exemplars, program=shown,
                                          problem=engine.item.problem, format_instruction=engine.item.format_instruction)
            else:
                own = next(e for e in entries if e["agent"] == i and e["round"] == 0)["text"]
                content = XV_REFINE.render(role=roles[i], own=own, buffer=_buffer_text(_top(entries)),
                                           problem=engine.item.problem,
                                           format_instruction=engine.item.format_instruction)
            batch.append(V.variant(requests[i], f"xolver+program:r{r}" if program else f"xolver:r{r}",
                                   messages=[{"role": "user", "content": content}], template_id=(
                                       XV_AGENT if r == 0 else XV_REFINE).id, role=f"member={i}"))
        new = []
        for i, (request, response) in enumerate(zip(batch, V.complete_all(client, batch))):
            e = entry(request, response, item, i, step=f"agent_r{r}")
            calls.append(e)
            new.append({"agent": i, "round": r, "text": response.text or "", "answer": e["answer"] if e["valid"] else None})
        judge_round(new, r)
        entries += new
    buffer = _top(entries)
    top_score = buffer[0]["score"]
    tied = [e for e in buffer if e["score"] == top_score and e["answer"]]
    final = buffer[0]
    if len(tied) > 1:                                  # several top-scored answers: the most frequent, then rank
        labels = cluster([e["answer"] for e in tied], item.answer_format)
        counts = Counter(labels)
        best = max(counts.values())
        final = next(e for e, lab in zip(tied, labels) if counts[lab] == best)
    return base_payload(job, item, seed, members, calls=calls, roles=roles, judge=judge,
                        retrieved=[m["item_id"] for m in retrieved],
                        entries=[{k: e[k] for k in ("agent", "round", "answer", "score")} for e in entries],
                        buffer=[{k: e[k] for k in ("agent", "round", "answer", "score")} for e in buffer],
                        final_answer=final["answer"], program_answer=program["answer"] if program else None,
                        program_shown=bool(program), stage0_cost_usd=0.0,
                        program_cost_usd=program_cost(rec) if program else 0.0,
                        memory_entry={"item_id": item.item_id, "problem": engine.item.problem, "solution": final["text"]})


def grade_xolver(payload, item, correct):
    return {"final_answer": payload["final_answer"], "final_correct": float(correct(payload["final_answer"])),
            "entries_correct": [correct(e["answer"]) for e in payload["entries"]],
            "buffer_correct": [correct(e["answer"]) for e in payload["buffer"]],
            "judge_scores": [e["score"] for e in payload["entries"]],
            "program_answer": payload.get("program_answer"),
            "program_correct": bool(payload.get("program_answer")) and correct(payload.get("program_answer")),
            "retrieved": payload["retrieved"],
            "resource_cost_usd": sum(float(c["resource_cost_usd"]) for c in payload["calls"]) + payload["program_cost_usd"]}


# ----------------------------------------------------------------------------- Self-Refine
def run_self_refine(client, package, job, item, seed, ctx):
    engine, requests, members = setup(client, package, item, seed)
    member = strongest_index(engine, package)
    rec = record(package, "mm", item.item_id, seed)
    texts, answers = stage0(rec, len(members))
    solution, answer = texts[member], answers[member]
    calls, history = [], [{"iteration": 0, "answer": answer}]
    stop = "max_iterations"
    for it in range(1, SELF_REFINE_MAX + 1):
        fb_request = V.variant(requests[member], f"self_refine:fb{it}", messages=[{"role": "user", "content":
                               SR_FEEDBACK.render(problem=engine.item.problem, solution=solution)}],
                               template_id=SR_FEEDBACK.id, role=f"feedback={it}")
        fb = client.complete(fb_request)
        calls.append(entry(fb_request, fb, item, 2 * it - 1, step="feedback", iteration=it))
        refused(calls)
        if not fb.ok or fb.truncated:
            stop = "feedback_failed"
            break
        if "it is correct" in (fb.text or "").lower():
            stop = "feedback_says_correct"
            break
        rf_request = V.variant(requests[member], f"self_refine:rf{it}", messages=[{"role": "user", "content":
                               SR_REFINE.render(problem=engine.item.problem, solution=solution, feedback=fb.text,
                                                format_instruction=engine.item.format_instruction)}],
                               template_id=SR_REFINE.id, role=f"refine={it}")
        rf = client.complete(rf_request)
        e = entry(rf_request, rf, item, 2 * it, step="refine", iteration=it)
        calls.append(e)
        refused(calls)
        if e["valid"] and e["answer"]:
            solution, answer = rf.text, e["answer"]
        history.append({"iteration": it, "answer": answer})
    return base_payload(job, item, seed, members, member=member, calls=calls, history=history, stop=stop,
                        final_answer=answer, stage0_answer=answers[member],
                        stage0_cost_usd=V6.stage0_cost(rec, member))


def grade_self_refine(payload, item, correct):
    return {"final_answer": payload["final_answer"], "final_correct": float(correct(payload["final_answer"])),
            "stage0_correct": correct(payload["stage0_answer"]), "stop": payload["stop"],
            "iterations": max(h["iteration"] for h in payload["history"]),
            "history_correct": [correct(h["answer"]) for h in payload["history"]],
            "resource_cost_usd": sum(float(c["resource_cost_usd"]) for c in payload["calls"]) + payload["stage0_cost_usd"]}


# ----------------------------------------------------------------------------- Dynamic Cheatsheet (cumulative)
def dc_answer(text, fmt):
    found = re.findall(r"<answer>\s*(.*?)\s*</answer>", text or "", re.S | re.I)
    if found:
        raw = found[-1].strip()
        boxed = extract_answer(raw) if "\\boxed" in raw else clean_answer(raw)
        return normalize(boxed, fmt) if boxed else None
    fallback = extract_answer(text or "")
    return normalize(fallback, fmt) if fallback else None


def dc_sheet(text, previous):
    found = re.findall(r"<cheatsheet>(.*?)</cheatsheet>", text or "", re.S | re.I)
    return found[-1].strip() if found and found[-1].strip() else previous


# Dynamic Cheatsheet's code-execution loop (dynamic_cheatsheet/language_model.py, LanguageModel.generate, and
# utils/execute_code.py): a Python block ending right before "EXECUTE CODE!" is run, its output is appended, and the
# model is asked to proceed, for up to three execution rounds. Code runs in MathMage's local sandbox (20 s limit).
DC_FLAG, DC_ROUNDS = "EXECUTE CODE!", 3
DC_CONTINUE = ("Proceed with any additional steps required and provide the completed solution. If everything is already "
               "complete, type FINAL ANSWER and submit it in the expected format. If you are stuck, please try "
               "alternative methods to solve the problem and provide the final solution.")
DC_LAST = (" (This is the last round. No more code execution will be allowed. Please present your final solution "
           "now.)")


def dc_run_code(engine, text):
    if "```python" not in text:
        return ""
    try:
        code = text.split("```python", 1)[1].split("```", 1)[0].strip()
    except IndexError:
        return "PYTHON CODE OUTPUT:\n```\nError: No valid Python code block found.\n```"
    lines = code.splitlines() or [""]
    last = lines[-1].rstrip()
    if not last.startswith(("print(", "#", " ", "\t")) and "return" not in last:
        lines[-1] = f"print({last})"
    result = engine.sandbox.run("\n".join(lines))
    if result.error == "program timed out":
        out = "Execution took too long, aborting..."
    else:
        out = (result.stdout or "").strip()
        if not out:
            err = (result.stderr or "").strip() or (result.error or "")
            out = (f"Error in execution: {err}" if err else "(No output was generated. It is possible that you did not "
                   "include a print statement in your code. If you want to see the output, please include a print "
                   "statement.)")
    return f"Output of the Python code above:\n```\n{out}\n```"


def dc_generate(client, base, prompt, item, engine, calls):
    history, final, depth = [{"role": "user", "content": prompt}], "", 1
    while True:
        request = V.variant(base, f"dc_cu:generator:d{depth}", messages=list(history),
                            template_id=DC_IDS["generator"], role=f"generator={depth}")
        response = client.complete(request)
        calls.append(entry(request, response, item, depth - 1, step="generator", depth=depth))
        refused(calls)
        output = response.text or "(No response generated)"
        if DC_FLAG in output:
            pre = output.split(DC_FLAG)[0].strip()
            if len(pre) >= 3 and pre.endswith("```"):
                executed = dc_run_code(engine, pre).strip() or "(No code block found to execute)"
                current = f"{pre}\n{DC_FLAG}\n\n{executed}"
                final = f"{final}\n\n{current}".strip()
                if depth <= DC_ROUNDS:
                    history += [{"role": "assistant", "content": current},
                                {"role": "user", "content": DC_CONTINUE + (DC_LAST if depth == DC_ROUNDS else "")}]
                    depth += 1
                    continue
                return f"{final}\n\n{current}".strip()
        return f"{final}\n\n{output}".strip()


def run_dc(client, package, job, item, seed, ctx):
    engine, requests, members = setup(client, package, item, seed)
    member = strongest_index(engine, package)
    sheet = ctx["cheatsheet"]
    question = f"{engine.item.problem}\n\n{engine.item.format_instruction}".strip()
    calls = []
    output = dc_generate(client, requests[member], DC_GENERATOR.replace("[[QUESTION]]", question)
                         .replace("[[CHEATSHEET]]", sheet), item, engine, calls)
    answer = dc_answer(output, item.answer_format)
    cur_request = V.variant(requests[member], "dc_cu:curator", messages=[{"role": "user", "content": DC_CURATOR
                            .replace("[[QUESTION]]", question).replace("[[MODEL_ANSWER]]", output)
                            .replace("[[PREVIOUS_CHEATSHEET]]", sheet)}],
                            template_id=DC_IDS["curator"], role="curator")
    cur = client.complete(cur_request)
    calls.append(entry(cur_request, cur, item, len(calls), step="curator"))
    refused(calls)
    new_sheet = dc_sheet(cur.text, sheet) if cur.ok and not cur.truncated else sheet
    return base_payload(job, item, seed, members, member=member, calls=calls, final_answer=answer,
                        generator_output=output, code_rounds=sum(c.get("step") == "generator" for c in calls) - 1,
                        cheatsheet_before=sheet, cheatsheet_after=new_sheet, chain=list(ctx["chain"]),
                        position=ctx["position"])


def grade_dc(payload, item, correct):
    return {"final_answer": payload["final_answer"], "final_correct": float(correct(payload["final_answer"])),
            "position": payload["position"], "cheatsheet_words": len(payload["cheatsheet_after"].split()),
            "code_rounds": payload.get("code_rounds", 0),
            "resource_cost_usd": sum(float(c["resource_cost_usd"]) for c in payload["calls"])}


# ----------------------------------------------------------------------------- Self-MoA
def run_self_moa(client, package, job, item, seed, ctx):
    engine, requests, members = setup(client, package, item, seed)
    member = strongest_index(engine, package)
    samples = sc_samples(package, item.item_id, seed)
    listed = "\n".join(f"{j + 1}. {s['text']}" for j, s in enumerate(samples))
    messages = [{"role": "system", "content": F5.MOA.render(responses=listed)},
                {"role": "user", "content": F5.MOA_QUERY.render(problem=engine.item.problem,
                                                                 format_instruction=engine.item.format_instruction)}]
    request = V.variant(requests[member], "self_moa", messages=messages, template_id=F5.MOA.id,
                        model_key=STRONGEST[package], role="aggregator")
    response = client.complete(request)
    return base_payload(job, item, seed, members, aggregator=STRONGEST[package], calls=[entry(request, response, item, 0)],
                        samples=[{"k": s["k"], "seed": s.get("seed", seed), "member": s.get("member", member),
                                  "answer": s["answer"]} for s in samples],
                        samples_cost_usd=sum(float(s["cost"]) for s in samples))


def grade_self_moa(payload, item, correct):
    call = payload["calls"][0]
    answers = [s["answer"] for s in payload["samples"]]
    chosen = call["answer"] or V6.majority(answers, item.answer_format)
    return {"final_answer": chosen, "final_correct": float(correct(chosen)), "aggregator_valid": bool(call["answer"]),
            "samples_correct": [correct(a) for a in answers],
            "resource_cost_usd": float(call["resource_cost_usd"]) + payload["samples_cost_usd"]}


# ----------------------------------------------------------------------------- program-of-thought SC (2026 team)
def run_pot(client, package, job, item, seed, ctx):
    engine, requests, members = setup(client, package, item, seed)
    rec = record(package, "mm", item.item_id, seed)
    forward = engine._request(engine.checker, engine._forward_template, "verify_forward", "checker",
                              problem=engine.item.problem, format_instruction=engine.item.format_instruction)
    require_stage0_match(client, forward)
    recorded = next((c for c in rec["candidates"] if c["id"] == "s0-tool"), None)
    programs = [{"k": 0, "answer": recorded.get("answer") if recorded and recorded.get("valid", True) else None,
                 "recorded": True, "cost": program_cost(rec)}]
    batch = [V.variant(forward, f"pot:k={k}", role=f"program={k}") for k in range(1, SC_K)]
    calls = []
    for k, (request, response) in enumerate(zip(batch, V.complete_all(client, batch)), 1):
        e = entry(request, response, item, k)
        code = python_code(response.text) if response.ok and not response.truncated else ""
        answer, run = None, None
        if code and engine._can_execute():
            result = engine._execute(code, "independent_forward")
            stdout = result.stdout or ""
            run = {"executed": result.executed, "exit_code": result.exit_code, "error": result.error}
            if result.executed and result.exit_code == 0 and not result.error:
                lines = [ln for ln in stdout.splitlines() if ln.strip().upper().startswith("ANSWER:")]
                raw = lines[-1].split(":", 1)[1].strip() if lines else None
                if raw and raw.upper() != "NONE":
                    answer = normalize(raw, item.answer_format)
        e.update(answer=answer, execution=run, code_sha256=digest(code) if code else None)
        calls.append(e)
        programs.append({"k": k, "answer": answer, "recorded": False, "cost": float(e["resource_cost_usd"])})
    return base_payload(job, item, seed, members, coder=engine.checker, calls=calls, programs=programs)


def grade_pot(payload, item, correct):
    answers = [p["answer"] for p in payload["programs"]]
    corr = [correct(a) for a in answers]
    return {"answers": answers, "correct": corr, "final_correct": plurality(answers, corr, item.answer_format),
            "resource_cost_usd": sum(float(p["cost"]) for p in payload["programs"])}


# ----------------------------------------------------------------------------- ZPD graduated-help trial
Z3_WORDS = 400          # the partial worked solution is asked to stay under 250 words; the screen allows 400


def screen(text, limit, engine):
    """The deployed hint screen (structural audit and the answer filter); Z3 allows up to Z3_WORDS words."""
    reasons = []
    if not text.strip():
        reasons.append("empty")
    if len(text.split()) > limit:
        reasons.append(f"exceeds {limit} words")
    if re.search(r"\\(?:boxed|fbox)\s*\{|\b(?:final answer|answer is|answer equals)\b", text, re.I):
        reasons.append("explicit answer marker")
    if "```" in text:
        reasons.append("code or complete-solution block")
    if text and engine._answer_leak(text):
        reasons.append("contains a candidate final answer")
    if limit == 120 and structural_audit(text).structural_pass != (not [r for r in reasons if "candidate" not in r]):
        raise AssertionError("local screen disagrees with the deployed structural audit")
    return reasons


def zpd_candidates(package, item_id, seed, rec=None):
    """(learner, tutor, level) of every wrong member with a right teammate and a certificate (audited grades)."""
    rec = rec or record(package, "mm", item_id, seed)
    correct = V6.correct_of(item_id)
    stage = [c for c in rec["checkpoint"]["stage0"] if c["id"] != "s0-tool"]
    right = [i for i, c in enumerate(stage) if usable(c) and correct(c.get("answer"))]
    out = []
    if not right:
        return out
    for i, c in enumerate(stage):
        if i in right or not certificate(c.get("text") or ""):
            continue
        out.append({"learner": i, "tutor": V6.pick(right, item_id, seed, i, "zpd", "tutor"),
                    "level": V6.pick(HINT_LEVELS, item_id, seed, i, "zpd", "level")})
    return out


def run_zpd(client, package, job, item, seed, ctx):
    rec = record(package, "mm", item.item_id, seed)
    spec = ctx["zpd"]
    learner, tutor, level = spec["learner"], spec["tutor"], spec["level"]
    checkpoint = rec["checkpoint"] if client.live else V6.mock_checkpoint(rec["checkpoint"])
    engine = V6.restored(client, package, item, seed, checkpoint)
    lc, tc = engine._latest_candidate(learner), engine._latest_candidate(tutor)
    role = f"zpd:m{learner}:t{tutor}"
    p, fi = engine.item.problem, engine.item.format_instruction
    first = [engine._request(engine.members[learner], SOLVE, "zpd_retry", f"{role}:Z0", problem=p,
                             format_instruction=fi, cards=engine._cards()),
             engine._request(engine.members[tutor], HINT, "zpd_hint", f"{role}:Z1:{level}", problem=p,
                             attempt=lc.certificate, hint_kind=HINT_KINDS[level]),
             engine._request(engine.members[tutor], HINT_INFORMED, "zpd_hint_informed", f"{role}:Z2:{level}", problem=p,
                             solution=tc.text, attempt=lc.certificate, hint_kind=HINT_KINDS[level]),
             engine._request(engine.members[tutor], WORKED_PARTIAL, "zpd_worked", f"{role}:Z3", problem=p,
                             solution=tc.text)]
    responses = engine._independent_calls(first)
    helps = {}
    for arm, response, limit in (("Z1", responses[1], 120), ("Z2", responses[2], 120), ("Z3", responses[3], Z3_WORDS)):
        text = response.text if response.ok and not response.truncated else ""
        reasons = screen(text, limit, engine)        # screened against stage-0 candidates only, as deployed
        helps[arm] = {"text": text, "delivered": not reasons, "reasons": reasons, "words": len(text.split())}
    retry = engine._candidate(responses[0], learner, "zpd_retry")
    outcomes = {"Z0": {"answer": retry.answer if retry.valid else None, "valid": retry.valid, "delivered": True}}
    arms = [a for a in ("Z1", "Z2", "Z3") if helps[a]["delivered"]]
    second = [engine._request(engine.members[learner], SOLVE_SCAFFOLD, "zpd_resolve", f"{role}:{a}", problem=p,
                              format_instruction=fi, note=helps[a]["text"]) for a in arms]
    for a, response in zip(arms, engine._independent_calls(second) if second else []):
        c = engine._candidate(response, learner, "zpd_resolve")
        outcomes[a] = {"answer": c.answer if c.valid else None, "valid": c.valid, "delivered": True}
    for a in ("Z1", "Z2", "Z3"):
        outcomes.setdefault(a, {"answer": None, "valid": False, "delivered": False})
    return {"job": job["id"], "method": job["method"], "item_id": item.item_id, "seed": seed,
            "condition": f"zpd:m{learner}", "members": list(engine.members), "learner": learner, "tutor": tutor,
            "level": level, "helps": helps, "outcomes": outcomes, "calls": engine.calls,
            "learner_answer": lc.answer, "tutor_answer": tc.answer}


def grade_zpd(payload, item, correct):
    rescued = {a: bool(o["delivered"] and o["answer"] and correct(o["answer"])) for a, o in payload["outcomes"].items()}
    need = next((a for a in ("Z0", "Z1", "Z2", "Z3") if rescued[a]), None)
    return {"learner": payload["learner"], "tutor": payload["tutor"], "level": payload["level"],
            "learner_correct": correct(payload["learner_answer"]), "tutor_correct": correct(payload["tutor_answer"]),
            "rescued": rescued, "delivered": {a: o["delivered"] for a, o in payload["outcomes"].items()},
            "help_needed": need, "words": {a: h["words"] for a, h in payload["helps"].items()},
            "cost_by_arm": {a: sum(float(c.get("resource_cost_usd") or 0) for c in payload["calls"]
                                   if f":{a}" in (c.get("role") or "")) for a in ("Z0", "Z1", "Z2", "Z3")},
            "resource_cost_usd": sum(float(c.get("resource_cost_usd") or 0) for c in payload["calls"])}


# ----------------------------------------------------------------------------- methods, jobs, chains
METHODS = {"deep": (run_deep, grade_deep), "cisc": (run_cisc, grade_cisc), "reconcile": (run_reconcile, grade_reconcile),
           "debate3": (run_debate3, grade_debate3), "xolver": (run_xolver, grade_xolver),
           "self_refine": (run_self_refine, grade_self_refine), "dc": (run_dc, grade_dc),
           "self_moa": (run_self_moa, grade_self_moa), "pot": (run_pot, grade_pot), "zpd": (run_zpd, grade_zpd)}
CHAINED = {"xolver", "dc"}


def zpd_units(package, items, seeds):
    units = []
    for item_id in items:
        for s in seeds:
            for spec in zpd_candidates(package, item_id, s):
                units.append([item_id, s, spec["learner"], spec["tutor"], spec["level"]])
    return units


_JOBS = {}


def jobs(package, phase, with_units=True):
    """The phase's jobs (cached per process: the ZPD units grade every fifth-wave stage-0 answer)."""
    key = (package, phase, with_units)
    if key not in _JOBS:
        _JOBS[key] = _jobs(package, phase, with_units)
    return [dict(j) for j in _JOBS[key]]


def _jobs(package, phase, with_units):
    if phase == "a":
        items = wave4_items()
        deep = [[i, s] for i in items for s in FIT_SEEDS[package]]
        cisc = [[i, s] for i in items for s in SEEDS4[package]]
        return [{"id": "v9a_deep_m", "method": "deep", "effort": "medium", "line": "fit", "units": deep},
                {"id": "v9a_deep_h", "method": "deep", "effort": "high", "line": "fit", "units": deep},
                {"id": "v9a_cisc", "method": "cisc", "line": "fit", "units": cisc}]
    items = wave5_items()
    units = [[i, s] for i in items for s in SEEDS5[package]]
    xolver = [[i, s] for i in items for s in XOLVER_SEEDS[package]]
    out = [{"id": "v9b_zpd", "method": "zpd", "line": "zpd",
            "units": zpd_units(package, items, SEEDS5[package]) if with_units else []},
           {"id": "v9b_reconcile_p", "method": "reconcile", "line": "base", "units": units},
           {"id": "v9b_self_refine", "method": "self_refine", "line": "base", "units": units},
           {"id": "v9b_self_moa", "method": "self_moa", "line": "base", "units": units},
           {"id": "v9b_cisc", "method": "cisc", "line": "base", "units": units}]
    if package == "sat26":
        out.append({"id": "v9b_pot", "method": "pot", "line": "base", "units": units})
    out += [{"id": "v9b_debate_p3", "method": "debate3", "line": "base", "units": units},
            {"id": "v9b_dc_cu", "method": "dc", "line": "base", "units": units},
            {"id": "v9b_xolver_p", "method": "xolver", "line": "base", "units": xolver}]
    return out


def unit_name(job, unit):
    if job["method"] == "zpd":
        return V.name_of(unit[0], int(unit[1]), f"zpd:m{unit[2]}")
    return V.name_of(unit[0], int(unit[1]), "full")


def chains(job):
    """Chained methods run per (contest, seed) chain, problems in item-id order (a fixed order, no labels)."""
    by = defaultdict(list)
    for unit in job["units"]:
        by[(item_of(unit[0]).benchmark, int(unit[1]))].append(unit)
    return {key: sorted(units, key=lambda u: u[0]) for key, units in sorted(by.items())}


def job_dir(package, job_id):
    return OUT / package / job_id


def job_plan_id(plan, package, job_id):
    return digest([plan["sha256"], package, job_id])


def read_own(plan, package, job, unit):
    path = job_dir(package, job["id"]) / "agent" / unit_name(job, unit)
    cond = f"zpd:m{unit[2]}" if job["method"] == "zpd" else "full"
    return read_record(path, plan_id=job_plan_id(plan, package, job["id"]), mode=plan.get("mode", "live"),
                       identity={"item_id": unit[0], "seed": int(unit[1]), "condition": cond})


def process(client, package, job, unit, plan, ctx=None):
    target = job_dir(package, job["id"])
    out = target / "agent" / unit_name(job, unit)
    if out.exists():
        return False
    item_id, seed = unit[0], int(unit[1])
    item = item_of(item_id)
    ctx = dict(ctx or {})
    if job["method"] == "zpd":
        ctx["zpd"] = {"learner": int(unit[2]), "tutor": int(unit[3]), "level": unit[4]}
    run_fn, grade_fn = METHODS[job["method"]]
    payload = run_fn(client, package, job, item, seed, ctx)
    refused(payload["calls"])
    correct = V6.correct_of(item_id)
    graded = {"job": job["id"], "method": job["method"], "item_id": item_id, "benchmark": item.benchmark,
              "family_id": item.family_id, "split": item.split, "item_date": item.item_date, "seed": seed,
              "new_cost_usd": sum(float(c.get("cost_usd") or 0) for c in payload["calls"]),
              **grade_fn(payload, item, correct)}
    mode = "live" if client.live else "mock"
    atomic_json(out, seal_record(payload, plan_id=job_plan_id(plan, package, job["id"]), mode=mode))
    atomic_json(target / "graded" / out.name, graded)
    return True


def run_chain(client, package, job, units, plan, guard=None):
    """One chain, in order; resumable (earlier units' records carry the cheatsheet or the memory)."""
    sheet, memory, done = DC_EMPTY, [], 0
    for position, unit in enumerate(units):
        path = job_dir(package, job["id"]) / "agent" / unit_name(job, unit)
        if not path.exists():
            if guard is not None and guard.reason():
                return done, f"stopped: {guard.reason()}"
            ctx = {"cheatsheet": sheet, "memory": list(memory), "chain": [u[0] for u in units], "position": position}
            done += bool(process(client, package, job, unit, plan, ctx))
        rec = read_own(plan, package, job, unit)
        if job["method"] == "dc":
            sheet = rec["cheatsheet_after"]
        else:
            memory.append(rec["memory_entry"])
    return done, "complete"


# ----------------------------------------------------------------------------- plan
DESIGN = LIVE / "program_v9" / "DESIGN.md"
ARTIFACTS = {"cisc": LIVE / "program_v9" / "cisc_artifact.json"}
PER_UNIT_USD = {  # planning only: new-call cost per unit in the v9 pilot (fourth-wave units), rounded up ~25%
    "sat26": {"deep_m": 0.0097, "deep_h": 0.022, "cisc": 0.0036, "reconcile_p": 0.012, "debate_p3": 0.04,
              "xolver_p": 0.06, "self_refine": 0.0145, "dc_cu": 0.017, "self_moa": 0.0026, "pot": 0.0048, "zpd": 0.03},
    "lane": {"deep_m": 0.00077, "deep_h": 0.0031, "cisc": 0.00017, "reconcile_p": 0.0014, "debate_p3": 0.003,
             "xolver_p": 0.0038, "self_refine": 0.001, "dc_cu": 0.0012, "self_moa": 0.00042, "zpd": 0.0019}}


def frozen_state(package, phase):
    state = {"driver_sha256": file_digest(Path(__file__)),
             "v6_runner_sha256": file_digest(REPO / "scripts" / "v6_followup.py"),
             "guard_sha256": file_digest(REPO / "scripts" / "v6_worker_guarded.py"),
             "grading_child_sha256": file_digest(REPO / "scripts" / "v6_grading_child.py"),
             "grading_audit_sha256": file_digest(REPO / "paper" / "grading_audit.py"),
             "dc_prompts_sha256": {p.name: file_digest(p) for p in sorted(DC_DIR.glob("*.txt"))},
             "design_sha256": file_digest(DESIGN),
             "plans_sha256": {"v6": V6.read_plan_file("plan.json")["sha256"],
                              "v6_sat26": V6.read_plan_file("plan_sat26.json")["sha256"],
                              "v7": plan_json(LIVE / "program_v7" / "plan_v7.json")["sha256"],
                              "v8b": plan_json(LIVE / "program_v8" / "plan_v8b.json")["sha256"],
                              "v8c": plan_json(LIVE / "program_v8" / "plan_v8c.json")["sha256"]},
             "mathmage_d_artifact_sha256": file_digest(LIVE / "program_v8" / "mathmage_d_artifact.json"),
             "registries": {r: {"items_sha256": file_digest(paths.DATA / r / "items.parquet"),
                                "answers_sha256": file_digest(paths.DATA / r / "answers.parquet")}
                            for r in ("registry_v6", "registry_v8", "registry_v8c")},
             "models_sha256": file_digest(paths.CONFIGS / "models.yaml"),
             "extended_models": {k: EXT.models[k].model_dump(mode="json", by_alias=True) for k in EXT_KEYS},
             "templates": {t.id: t.text for t in NEW_TEMPLATES + (V.DEBATE, F5.MOA, F5.MOA_QUERY, HINT, SOLVE,
                                                                  SOLVE_SCAFFOLD)},
             "dc_template_ids": DC_IDS, "program_label": PROGRAM_LABEL,
             "settings": {"reconcile_rounds": RECONCILE_ROUNDS, "xolver": [XOLVER_M, XOLVER_DRAFT, XOLVER_K,
                                                                           XOLVER_EXEMPLAR_CHARS],
                          "self_refine_max": SELF_REFINE_MAX, "sc_k": SC_K, "xolver_seeds": XOLVER_SEEDS[package],
                          "z3_words": Z3_WORDS, "dc_code_rounds": DC_ROUNDS, "dc_continue": DC_CONTINUE + DC_LAST},
             "lines": {k: v[package] for k, v in LINES.items()}}
    if phase == "b":
        state["plan_v9a_sha256"] = read_plan("a")["sha256"]
        for name, path in ARTIFACTS.items():
            if not path.exists():
                raise SystemExit(f"{path.name} is missing; fit it (scripts/v9_fit.py) before freezing plan v9b")
            state[f"{name}_artifact_sha256"] = file_digest(path)
        state["v9_fit_sha256"] = file_digest(REPO / "scripts" / "v9_fit.py")
    return state


def estimate(package, phase):
    out = {}
    for job in jobs(package, phase):
        key = job["id"].split("_", 1)[1]
        u = PER_UNIT_USD[package].get(key, 0.0)
        out[job["id"]] = {"units": len(job["units"]), "per_unit_usd": u, "expected_usd": round(u * len(job["units"]), 3)}
    return out


def schedule_of(job_list):
    return [{**{k: v for k, v in j.items() if k != "units"}, "n_units": len(j["units"]), "units": j["units"],
             "units_sha256": digest(j["units"])} for j in job_list]


ANALYSIS_PLAN = {
    "a": {"purpose": [
        "Fitting only (the fourth wave's fresh set, development data): the think-harder action's ability per team "
        "and effort (MAP under the frozen posterior, deep answers conditioned on the stage-0 pool and the truth), "
        "its abstention rate and cost estimate (median recorded cost), and whether the deep call shares its "
        "member's identity in the response model (the higher conditional likelihood on these data); CISC's "
        "temperature per team (grid of 80 log-spaced values in [1e-4, 1e4], the midpoint in log T of the "
        "highest-accuracy plateau). scripts/v9_fit.py writes program_v9/mathmage_h_artifact.json and "
        "program_v9/cisc_artifact.json, whose hashes plan v9b binds before any fifth-wave v9 call.",
        "No fifth-wave outcome of any v9 method is observed before plan v9b is frozen."]},
    "b": {"primary": [
        "Family L (literature baselines), each team: MathMage-D (frozen in plan v8b) minus each of ReConcile + "
        "program, debate + program with two and with three revision rounds, Xolver + program, Self-Refine, "
        "Dynamic Cheatsheet (DC-Cu), Self-MoA, CISC and program-of-thought self-consistency; Holm across the "
        "team's nine contrasts.",
        "Family Z (ZPD ladder), each team: rescue-rate differences Z2 - Z0, Z3 - Z0 and Z2 - Z1 (intention to "
        "treat: an undelivered hint or partial solution counts as no rescue); Holm across the three.",
        "Estimator (family L): paired macro difference over the fifth wave's six contest cells, "
        "family-clustered bootstrap 95% CI (2,000 draws; crossed with seeds for the open roster), two-sided "
        "bootstrap p (paper/v4_results.contrast), on the units both methods ran. Family Z: paired mean over units "
        "(learner states), family-clustered bootstrap.",
        "The open roster's self-consistency-based baselines pool the eight seeds' stage-0 samples: CISC and PoT-SC "
        "are expectations over 300 random five-sample subsets per problem (as its SC@5)."],
        "secondary": [
        "MathMage-D minus each literature baseline at the baseline's mean cost (MathMage-D's price curve, "
        "descriptive); each method's mean cost and its ratio to MathMage-D's.",
        "ReConcile with the program as a voter (weight = the largest recalibrated agent weight); Xolver's judge "
        "accuracy; Self-Refine's stopping; the cheatsheet's growth (descriptive).",
        "ZPD: delivery rates, rescue rates of every rung (Z0-Z3 and the recorded peer revision of the same "
        "learner), the help-needed distribution (lowest rescuing rung), delivered-only contrasts, and MathMage's "
        "spending and gains by stage-0 zone (all right, mixed, all wrong) - all descriptive."],
        "rules": [
        "Units are fixed here; no optional stopping, no added data after results. Every job and contrast of this "
        "plan is reported whatever its outcome.",
        "Scope (user decision 2026-11-19, before this plan): every method runs the members at the reasoning effort "
        "fixed in each team's plan; the effort controls and the think-harder action fitted in phase a are not part "
        "of this plan.",
        "Interactive baselines are shown the coder's program (v7's label) whenever it returned an answer, as every "
        "interactive baseline of waves 4-5 was. No method sees reference answers.",
        "Interim accuracy on the dashboard while jobs run is descriptive only; no decision depends on it.",
        "Transcriptions of every fifth-wave problem were checked by people against the source documents (user "
        "confirmation, 2026-11-18)."]}}
APPROVAL = ("User decisions of 2026-11-18 (AskUserQuestion, after the post-audit mock review): $83.88 top-up; effort "
            "controls 'Run + think-harder action'; baselines 'ReConcile, Multi-round debate, Xolver (reimplemented), "
            "Five cheaper methods'; ZPD 'Trial + reframe'; second seed 'If budget remains'. User decision of "
            "2026-11-19 (after the fourth-wave effort controls): effort controls and MathMage-H left out of plan v9b.")


def plan_file(phase):
    return OUT / f"plan_v9{phase}.json"


def read_plan(phase):
    plan = json.loads(plan_file(phase).read_text(encoding="utf-8"))
    if plan["sha256"] != digest({k: v for k, v in plan.items() if k != "sha256"}):
        raise ValueError(f"v9{phase} plan hash changed")
    return plan


def load_plan(package, phase):
    plan = read_plan(phase)
    expected, current = plan["frozen"][package], frozen_state(package, phase)
    for key, value in expected.items():
        if current.get(key) != value:
            raise ValueError(f"{key} differs from the frozen v9{phase} plan; the run must not proceed")
    scheduled = {j["id"]: j["units_sha256"] for j in plan["jobs"][package]}
    for job in jobs(package, phase):
        if scheduled.get(job["id"]) != digest(job["units"]):
            raise ValueError(f"units of {job['id']} differ from the frozen v9{phase} plan")
    return plan


def package_state(package, phase):
    command = [sys.executable, str(Path(__file__)), "state", "--package", package, "--phase", phase]
    result = subprocess.run(command, cwd=str(REPO), capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return json.loads(result.stdout.strip().splitlines()[-1])


def prereg(phase):
    OUT.mkdir(parents=True, exist_ok=True)
    path = plan_file(phase)
    if path.exists():
        raise SystemExit(f"{path.name} exists; the v9{phase} plan is frozen")
    states = {p: package_state(p, phase) for p in PACKAGES}
    plan = {"created_at_utc": now(), "mode": "live", "phase": phase, "approval": APPROVAL,
            "frozen": {p: s["frozen"] for p, s in states.items()},
            "jobs": {p: schedule_of(s["jobs"]) for p, s in states.items()},
            "estimates": {p: s["estimate"] for p, s in states.items()},
            "budget": {"soft_stop_usd": SOFT_STOP, "lines": LINES,
                       "spent_before_usd": BudgetLedger().summary()["spent_total"]},
            "analysis_plan": ANALYSIS_PLAN[phase]}
    if phase == "b":
        plan["artifacts"] = {n: json.loads(p.read_text(encoding="utf-8")) for n, p in ARTIFACTS.items()}
    plan["sha256"] = digest(plan)
    atomic_json(path, plan)
    lines = [f"# v9{phase} plan (sha256 `{plan['sha256']}`)", "", f"Frozen {plan['created_at_utc']}. {APPROVAL}", "",
             "| Package | Job | Units | Expected USD |", "|---|---|---|---|"]
    for package, schedule in plan["jobs"].items():
        for job in schedule:
            lines.append(f"| {package} | {job['id']} | {job['n_units']} | "
                         f"{plan['estimates'][package][job['id']]['expected_usd']:.2f} |")
    lines += ["", f"Soft stop ${SOFT_STOP}; spend before ${plan['budget']['spent_before_usd']:.2f}.", ""]
    for section, entries in ANALYSIS_PLAN[phase].items():
        lines += [f"## {section.capitalize()}", ""] + [f"- {e}" for e in entries] + [""]
    (OUT / f"PLAN_v9{phase}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    total = sum(j["expected_usd"] for s in plan["estimates"].values() for j in s.values())
    print(json.dumps({"file": path.name, "sha256": plan["sha256"], "total_usd": round(total, 2)}, indent=1))


# ----------------------------------------------------------------------------- guard and workers
class Guard:
    """Stop on STOP_V9, any provider fault, unreconciled billing or the global soft stop (as in v6-v8)."""

    def __init__(self, package, tag):
        self.package, self.ledger = package, BudgetLedger()
        self.attention = OUT / f"provider_attention_{package}_{tag}.json"
        self.lock = threading.RLock()

    def reason(self):
        if (OUT / "STOP_V9").exists():
            return "STOP_V9 requested"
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
                    raise BudgetExceeded(f"v9 stopped: {why}")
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
                raise BudgetExceeded("v9 provider health gate; see provider attention file")
            return response
        LLMClient.complete = guarded
        return original


def selected(package, phase, names):
    chosen = jobs(package, phase)
    if names:
        wanted = set(names.split(","))
        chosen = [j for j in chosen if j["id"] in wanted]
        if len(chosen) != len(wanted):
            raise SystemExit(f"unknown job in {names}")
    return chosen


def worker(package, phase, names, index, count, tag, threads=1):
    """One worker: its partition of every selected job, job-major (each job finishes before the next starts), with
    ``threads`` units (or chains) in flight at once. Any stop (guard, budget, provider fault, error) stops every
    thread after its current unit; a unit is written only when complete."""
    from concurrent.futures import ThreadPoolExecutor
    import traceback
    plan = load_plan(package, phase)
    guard = Guard(package, tag)
    state = {"package": package, "phase": phase, "jobs": names, "index": index, "of": count, "pid": os.getpid(),
             "threads": threads, "done": 0, "status": "running", "started_at_utc": now(), "plan_sha256": plan["sha256"]}
    status = OUT / "workers" / f"{package}_{tag}{index}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    chosen = selected(package, phase, names)
    clients = {LINES[j["line"]][package]: None for j in chosen}
    for line in clients:
        clients[line] = make_client(line)
    stop, lock = threading.Event(), threading.Lock()

    def halt(why):
        with lock:
            if not stop.is_set():
                state["status"] = why
                stop.set()

    def progress(done, current):
        with lock:
            state["done"] += done
            state["current"], state["updated_at_utc"] = current, now()
            atomic_json(status, state)

    def one_unit(job, unit):
        if stop.is_set():
            return
        why = guard.reason()
        if why:
            return halt(f"stopped: {why}")
        try:
            done = process(clients[LINES[job["line"]][package]], package, job, unit, plan)
        except BudgetExceeded as exc:
            return halt(f"stopped: {exc}")
        except Exception as exc:  # noqa: BLE001 - a driver fault stops the worker for review
            print(f"{now()} {job['id']} {unit}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", flush=True)
            return halt(f"stopped: error in {job['id']} {unit[0]} ({type(exc).__name__})")
        progress(bool(done), f"{job['id']} {unit[0]} s{unit[1]}")

    def one_chain(job, key, units):
        if stop.is_set():
            return
        try:
            done, why = run_chain(clients[LINES[job["line"]][package]], package, job, units, plan, guard)
        except BudgetExceeded as exc:
            return halt(f"stopped: {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"{now()} {job['id']} {key}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", flush=True)
            return halt(f"stopped: error in {job['id']} {key} ({type(exc).__name__})")
        progress(done, f"{job['id']} {key}")
        if why != "complete":
            halt(why)

    original = guard.install()
    try:
        for job in chosen:
            if stop.is_set():
                break
            if job["method"] in CHAINED:
                mine = [(key, units) for key, units in chains(job).items()
                        if int(digest(list(key))[:8], 16) % count == index]
                with ThreadPoolExecutor(max_workers=threads) as pool:
                    list(pool.map(lambda kv: one_chain(job, *kv), mine))
                continue
            mine = [u for u in job["units"] if V.partition(
                u[0], f"{u[1]}:{u[2]}" if job["method"] == "zpd" else int(u[1]), count) == index]
            with ThreadPoolExecutor(max_workers=threads) as pool:
                list(pool.map(lambda u: one_unit(job, u), mine))
        if not stop.is_set():
            state["status"] = "complete"
    finally:
        state["updated_at_utc"] = now()
        atomic_json(status, state)
        LLMClient.complete = original
        for c in clients.values():
            c.close()


def remaining(package, plan, names):
    left = 0
    for job in plan["jobs"][package]:
        if names and job["id"] not in names.split(","):
            continue
        directory = OUT / package / job["id"] / "graded"
        left += job["n_units"] - (len(list(directory.glob("*.json"))) if directory.exists() else 0)
    return left


def run(package, phase, names, count, tag, threads=1):
    plan = load_plan(package, phase)
    (OUT / "workers").mkdir(parents=True, exist_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    processes = []
    for index in range(count):
        log = open(OUT / "workers" / f"{package}_{tag}{index}.log", "a", encoding="utf-8")
        command = [sys.executable, "-u", str(Path(__file__)), "worker", "--package", package, "--phase", phase,
                   "--index", str(index), "--count", str(count), "--tag", tag, "--threads", str(threads)]
        if names:
            command += ["--jobs", names]
        processes.append(subprocess.Popen(command, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=flags))
    while any(p.poll() is None for p in processes):
        time.sleep(15)
    left = remaining(package, plan, names)
    result = {"time_utc": now(), "package": package, "phase": phase, "jobs": names or "all", "plan": plan["sha256"],
              "remaining_units": left, "exit_codes": [p.returncode for p in processes]}
    if left == 0:
        atomic_json(OUT / f"done_{package}_{tag}.json", result)
    print(json.dumps(result))


def check(package, phase):
    plan = load_plan(package, phase)
    balance = BudgetLedger().summary()
    done = {}
    for j in jobs(package, phase):
        d = job_dir(package, j["id"]) / "graded"
        done[j["id"]] = [len(list(d.glob("*.json"))) if d.exists() else 0, len(j["units"])]
    print(json.dumps({"plan": plan["sha256"], "package": package, "phase": phase,
                      "spent_total": balance["spent_total"], "pending": balance["pending_calls"],
                      "unreconciled": balance["unreconciled_calls"], "done": done,
                      "remaining_by_line": {l: BudgetLedger().remaining(v[package]) for l, v in LINES.items()}},
                     indent=1))


# ----------------------------------------------------------------------------- mocktest and pilot
def _small(job, n):
    if job["method"] in CHAINED:
        first = next(iter(chains(job).values()))
        return first[:n]
    return job["units"][:n]


def trial(client, package, job_list, n, plan):
    report = {}
    for job in job_list:
        units = _small(job, n)
        try:
            if job["method"] in CHAINED:
                run_chain(client, package, job, units, plan)
            else:
                for unit in units:
                    process(client, package, job, unit, plan)
            rows = [json.loads((job_dir(package, job["id"]) / "graded" / unit_name(job, u)).read_text(encoding="utf-8"))
                    for u in units]
            report[job["id"]] = {"units": len(rows), "final_correct": [r.get("final_correct") for r in rows],
                                 "resource_cost_usd": [round(float(r.get("resource_cost_usd") or 0), 5) for r in rows],
                                 "new_cost_usd": round(sum(float(r.get("new_cost_usd") or 0) for r in rows), 5)}
        except Exception as exc:  # noqa: BLE001 - report every failing path
            import traceback
            report[job["id"]] = f"FAILED: {type(exc).__name__}: {exc} | {traceback.format_exc()[-1500:]}"
    return report


def mocktest(package, phase, names=""):
    global OUT
    tmp = Path(tempfile.mkdtemp(prefix="v9_mock_"))
    OUT = tmp
    plan = {"mode": "mock", "sha256": digest(["v9-mock", package, phase])}
    client = make_client("smoke", live=False, cache_path=tmp / "cache.sqlite", ledger_path=tmp / "ledger.jsonl",
                         log_directory=tmp / "calls")
    report = trial(client, package, selected(package, phase, names), 2, plan)
    client.close()
    print(json.dumps({"tmp": str(tmp), "extended_models": EXT_KEYS, "report": report}, indent=1, default=str))


def pilot(package, names, n):
    """A few fourth-wave units per method (development data; no fifth-wave call), on the v9_pilot line: endpoint
    parameters, parsers, latency and unit costs for the plan's estimates."""
    global OUT
    OUT = LIVE / "program_v9" / "pilot"
    plan = {"mode": "live", "sha256": digest(["v9-pilot", package])}
    items = wave4_items()
    pick = sorted(items, key=lambda i: digest(["v9-pilot", i]))
    job_list = []
    for job in jobs(package, "b", with_units=False):
        if names and job["id"].replace("v9b_", "pilot_") not in names.split(",") and job["id"] not in names.split(","):
            continue
        job = dict(job, id=job["id"].replace("v9b_", "pilot_"), line="pilot")
        if job["method"] == "zpd":
            units = []
            for i in pick:
                units += [[i, 0, s["learner"], s["tutor"], s["level"]] for s in zpd_candidates(package, i, 0)]
                if len(units) >= n:
                    break
            job["units"] = units[:n]
        elif job["method"] in CHAINED:
            bench = item_of(pick[0]).benchmark
            job["units"] = [[i, 0] for i in sorted(i for i in items if item_of(i).benchmark == bench)][:n]
        else:
            job["units"] = [[i, 0] for i in pick[:n]]
        job_list.append(job)
    guard = Guard(package, "pilot")
    original = guard.install()
    client = make_client(LINES["pilot"][package])
    try:
        report = trial(client, package, job_list, n, plan)
    finally:
        LLMClient.complete = original
        client.close()
    print(json.dumps({"out": str(OUT), "report": report}, indent=1, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prereg", "state", "check", "worker", "run", "mocktest", "pilot"])
    parser.add_argument("--package", default="lane", choices=list(PACKAGES))
    parser.add_argument("--phase", default="b", choices=["a", "b"])
    parser.add_argument("--jobs", default="")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tag", default="")
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    tag = args.tag or f"{args.phase}_{digest(args.jobs)[:6] if args.jobs else 'all'}"
    try:
        if args.command == "prereg":
            prereg(args.phase)
        elif args.command == "state":
            print(json.dumps({"frozen": frozen_state(args.package, args.phase), "jobs": jobs(args.package, args.phase),
                              "estimate": estimate(args.package, args.phase)}))
        elif args.command == "check":
            check(args.package, args.phase)
        elif args.command == "mocktest":
            mocktest(args.package, args.phase, args.jobs)
        elif args.command == "pilot":
            pilot(args.package, args.jobs, args.n)
        elif args.command == "run":
            run(args.package, args.phase, args.jobs, args.workers, tag, args.threads)
        else:
            with file_lock(OUT / f".worker_{args.package}_{tag}{args.index}.lock"):
                worker(args.package, args.phase, args.jobs, args.index, args.count, tag, args.threads)
    finally:
        GUARD.CHILD.shutdown()
        GUARD.PARSE_CHILD.shutdown()
        child = grading_audit._STATE.get("child")
        if child is not None:
            child.shutdown()


if __name__ == "__main__":
    main()
