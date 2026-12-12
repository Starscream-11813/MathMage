r"""Grading audit of 2026-11-17: re-graded rows and robust answer equivalence for every analysis (no API calls).

From the fourth wave on, runs and analyses compared answers through the killable grading child of
scripts/v6_worker_guarded.py (amendments 58-64). Under heavy parallel load the child answered late: a comparison
that ran past the 30 s deadline returned False, both of its answers were then marked pathological, every later
comparison with either got a 0.75 s deadline, and each outcome was memoized. Plain pairs such as '38' against the
gold answer '38' were graded wrong, and answer clustering (votes, pluralities) could split one answer in two. Rows
recorded by programs v6 (only the unreported MathMage-R runs), v7 and v8 carry such grades. Independently, the frozen
numeric check accepts an infinite answer as equal to any finite one, in every program.

    python paper/grading_audit.py hang --strings <json list>   # classify candidate answers in isolation
    python paper/grading_audit.py build --programs program_v8   # re-grade one program (or several) into a part
    python paper/grading_audit.py merge    # combine the parts: the overlay, the change log, every grade used
    python paper/grading_audit.py report   # summarize the change log

hang     tests, one answer at a time and without load, whether the frozen parse finishes within 15 s (the frozen
         parse timeout is 5 s; an answer whose parse cannot finish ends every branch of the frozen exact_correct in
         False once the cleaned answers differ) and, for a candidate list, whether its comparison with the plain
         partner "0" runs past 30 s (amendment 59's test of a power tower). Writes grading_audit/hang.json.
build    re-grades every answer recorded in the given programs (default: all of them) with the frozen grader
         (mathmage.grading.verify.grade_answer, unchanged), one comparison at a time per process with a 60 s deadline,
         and recomputes every field the graders derived from grades -- per-step correctness, the stage-0 vote,
         pluralities, the USC and MoA fallbacks -- exactly as the graders computed them. Rows that change are written
         whole to the overlay; the change log lists every changed field; every (item, answer) grade used is kept.
         The recorded files are never modified. The fourth wave's hint trial (mech) and dense trial rows are
         re-graded as scripts/v6_followup.grade_mech / grade_dense (and run_mech, for the stage-0 member grades the
         run copied into each row) compute them (added 2026-11-18; the first build skipped them). Their agent
         records carry a content hash that read_record verifies, so they are never overlaid: an analysis that
         derives a label from a stage-0 grade (a hint arm's right or wrong tutor) reads the corrected graded row.
install  (paper/v6_results.py calls it, and every analysis imports v6_results first) answers equivalence questions
         with robust_exact_correct and serves the overlay's rows in place of the recorded ones.

robust_exact_correct returns what the frozen exact_correct returns, with two documented exceptions:
  * the frozen numeric check accepts an infinite answer as equal to any finite one (|x - y| = inf <= 1e-12 * inf), so
    '\infty' was graded right against the gold answer 357; a pair in which exactly one answer parses to an infinity is
    not equivalent (an answer such as '\lim_{n \to \infty} d_n = -1013 \ln 2026' parses to a finite value and is
    unaffected);
  * a comparison that cannot finish returns False, the frozen helper's timeout value, as before -- but only after a
    60 s deadline (10 s for the eight answers verified as power towers in isolation), never a load-dependent short
    one, and no answer is ever marked at run time.
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs" / "live_20261018"
AUDIT = RUNS / "grading_audit"
OVERLAY_FILE = AUDIT / "overlay.json"
HANG_FILE = AUDIT / "hang.json"
SLOW_FILE = AUDIT / "slow_pairs.json"
GRADES_FILE = AUDIT / "grades.json"
CHANGES_FILE = AUDIT / "changes.jsonl"
RUNTIME_LOG = AUDIT / "runtime_slow.jsonl"
PROGRAMS = ("program_open", "program_v3", "program_v4", "program_v5", "program_v6", "program_v7", "program_v8")
REGISTRIES = ("registry_v8", "registry_v8c", "registry_v6", "registry", "registry_ext")
DEADLINE_S = 60.0
HANG_DEADLINE_S = 15.0
TOWER_TEST_S = 30.0
TOWER_DEADLINE_S = 10.0
SLOW_LOG_S = 5.0

_STATE = {"guard": None, "child": None, "hang": frozenset(), "towers": frozenset(), "slow": {}, "overlay": {},
          "installed": False}
_LOCK = threading.Lock()
STATS = Counter()


# ----------------------------------------------------------------------------- robust equivalence
def _names_infinity(s):
    t = (s or "").lower()
    return "\\infty" in t or "∞" in t or "infinity" in t


@functools.lru_cache(maxsize=None)
def _infinite_value(s):
    """Whether the frozen parse of the cleaned answer s is an infinity (oo, -oo or zoo): '\\infty', '+\\infty',
    'E[T] = \\infty'; but not '\\lim_{n\\to\\infty} d_n = -1013 \\ln 2026', whose value is finite. Only answers that
    name infinity are parsed here (in process, by the frozen mv_parse with its own timeout)."""
    if not _names_infinity(s):
        return False
    parsed = _STATE["guard"].EQ.mv_parse(s)
    if not parsed:
        return False
    try:
        import sympy
        value = parsed[0]
        return bool(value in (sympy.oo, -sympy.oo, sympy.zoo) or getattr(value, "is_infinite", False) is True)
    except Exception:  # noqa: BLE001 - an unparseable value is not an infinity
        return False


def robust_exact_correct(gold, pred):
    """The frozen exact_correct (mathmage.grading.equiv), evaluated with generous deadlines; see the module doc."""
    eq = _STATE["guard"].EQ
    if pred is None:                                         # the frozen function's own early exits, in order
        return False
    g, p = eq.clean_answer(gold), eq.clean_answer(pred)
    if not p:
        return False
    if eq.is_approximation(p) and not eq.is_approximation(g):
        return False
    if g == p:                                               # (a decimal p equal to g implies a decimal g)
        return True
    decimal = eq._DECIMAL_RE.search(g or "") is None and eq._DECIMAL_RE.fullmatch(p.replace(" ", "")) is not None
    if _infinite_value(g) != _infinite_value(p):              # the frozen numeric check's inf <= 1e-12 * inf
        STATS["infinity rule"] += 1
        return False
    hang = _STATE["hang"]
    if g in hang or (not decimal and p in hang):
        STATS["parse cannot finish"] += 1
        return False
    key = f"{gold}\x00{pred}"
    if key in _STATE["slow"]:
        return _STATE["slow"][key]
    # An answer verified, unloaded, to run past 30 s against "0" (a power tower) can match a partner only on a fast
    # path that takes milliseconds; its pairs get a 10 s deadline. No answer is ever added to this set at run time.
    tower = g in _STATE["towers"] or p in _STATE["towers"]
    child = _STATE["child"]
    for _ in range(3):
        started = time.monotonic()
        result, status = child.request({"g": gold, "p": pred}, TOWER_DEADLINE_S if tower else DEADLINE_S)
        elapsed = time.monotonic() - started
        if status != "pipe":
            break
    else:
        raise RuntimeError(f"grading child failed three times on {gold!r} vs {pred!r}")
    if status == "deadline":
        STATS["tower deadline" if tower else "deadline"] += 1
        _log_runtime(gold, pred, False, elapsed, "tower deadline" if tower else "deadline")
        return False
    if elapsed > SLOW_LOG_S:
        _log_runtime(gold, pred, result, elapsed, "slow")
    return bool(result)


def _log_runtime(gold, pred, result, elapsed, kind):
    try:
        AUDIT.mkdir(parents=True, exist_ok=True)
        with _LOCK, open(RUNTIME_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"gold": gold, "pred": pred, "result": result, "elapsed_s": round(elapsed, 2),
                                 "kind": kind, "pid": os.getpid(), "argv0": Path(sys.argv[0]).name}) + "\n")
    except OSError:
        pass


def _load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else default
    except (OSError, ValueError):
        return default


# ----------------------------------------------------------------------------- the overlay
def _norm(path):
    return os.path.normcase(os.path.abspath(os.fspath(path)))


_ORIGINAL_READ_TEXT = Path.read_text


def _read_text(self, *args, **kwargs):
    overlay = _STATE["overlay"]
    if overlay:
        text = overlay.get(_norm(self))
        if text is not None:
            STATS["overlay reads"] += 1
            return text
    return _ORIGINAL_READ_TEXT(self, *args, **kwargs)


def install(guard, overlay=True):
    """Robust equivalence for the guard's package copy, and (overlay=True) the re-graded rows in place of the
    recorded ones. Idempotent; returns the guard."""
    if _STATE["installed"]:
        return guard
    _STATE["guard"] = guard
    child = guard.GradingChild()
    child.SPARES = 1                                         # one warm replacement, not eight: no extra load
    _STATE["child"] = child
    hang = _load_json(HANG_FILE, {})
    _STATE["hang"] = frozenset(hang.get("hang", []))
    _STATE["towers"] = frozenset(hang.get("towers", []))
    _STATE["slow"] = {f"{a}\x00{b}": bool(r) for a, b, r in _load_json(SLOW_FILE, {}).get("pairs", [])}
    robust = functools.lru_cache(maxsize=None)(robust_exact_correct)
    guard.EQ.exact_correct = robust
    guard.VERIFY.exact_correct = robust
    if overlay:
        rows = _load_json(OVERLAY_FILE, {}).get("rows", {})
        _STATE["overlay"] = {_norm(RUNS / rel): json.dumps(row) for rel, row in rows.items()}
        Path.read_text = _read_text
    _STATE["installed"] = True
    return guard


def _standalone_guard():
    import importlib.util
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("v6_worker_guarded", REPO / "scripts" / "v6_worker_guarded.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    return guard


# ----------------------------------------------------------------------------- grading
class Vaults:
    def __init__(self):
        import pandas as pd
        from mathmage.grading.vault import AnswerVault
        self.vaults, self.formats, self.gold = [], {}, {}
        for reg in REGISTRIES:
            answers = REPO / "data" / reg / "answers.parquet"
            if not answers.exists():
                continue
            frame = pd.read_parquet(answers)
            self.vaults.append(AnswerVault(frame))
            items = pd.read_parquet(REPO / "data" / reg / "items.parquet")
            for _, row in items.iterrows():
                self.formats.setdefault(row["item_id"], row["answer_format"])
            for _, row in frame.iterrows():
                self.gold.setdefault(row["item_id"], row["answer"])

    def vault_for(self, item_id):
        for v in self.vaults:
            try:
                v[item_id]
                return v
            except KeyError:
                continue
        raise KeyError(item_id)


class Grader:
    """The frozen grade_answer (through robust_exact_correct), memoized per (item, answer)."""

    def __init__(self, guard, vaults):
        self.verify, self.vaults = guard.VERIFY, vaults
        self.memo = {}

    def __call__(self, item_id, answer):
        if not answer:                                       # v6_followup.correct_of: bool(answer) and ...
            return False
        key = (item_id, answer)
        if key not in self.memo:
            self.memo[key] = bool(self.verify.grade_answer(item_id, answer, self.vaults.vault_for(item_id)).correct)
        return self.memo[key]


def majority(answers, fmt, cluster):
    """scripts/v6_followup.majority (= v8_parity.majority): the earliest answer of the largest cluster."""
    usable = [a for a in answers if a]
    if not usable:
        return None
    labels = cluster(usable, fmt)
    return usable[max(range(len(usable)), key=lambda j: (labels.count(labels[j]), -j))]


def plurality(answers, correct, fmt, cluster):
    """scripts/v8_fresh.plurality (= v8_parity, v4_results): expected plurality correctness, ties at random."""
    index = [i for i in range(len(answers)) if answers[i]]
    if not index:
        return 0.0
    labels = cluster([answers[i] for i in index], fmt)
    right = {lab for i, lab in zip(index, labels) if correct[i]}
    counts = Counter(labels)
    best = max(counts.values())
    tops = [lab for lab, k in counts.items() if k == best]
    return sum(lab in right for lab in tops) / len(tops)


def _valid(c):
    return c.get("valid", True) and not c.get("error")


def fix_mathmage(row, rec, fmt, grade, eq):
    """The row as mathmage.experiments.runner.grade_result computes it from re-graded candidates (and, for the fifth
    wave, final_correct as scripts/v8_fresh.process sets it)."""
    item = row["item_id"]
    new = copy.deepcopy(row)
    grades = new["candidate_grades"]
    by_id = {c["id"]: c for c in rec["candidates"]}
    for c in rec["candidates"]:
        answer = c.get("answer") if _valid(c) else None
        g = grades.get(c["id"])
        if g is None or g.get("extracted") != answer:
            raise ValueError(f"{item}: candidate {c['id']} does not match its recorded grade")
        g["correct"] = grade(item, answer)
    clusters = []
    for cid in rec["stage0"]:
        c = by_id[cid]
        if not _valid(c) or not c.get("answer"):
            continue
        for group in clusters:
            if eq.equivalent(c["answer"], group[0]["answer"], fmt):
                group.append(c)
                break
        else:
            clusters.append([c])
    winner = max(clusters, key=len)[0]["id"] if clusters else None
    new["initial_vote_id"] = winner
    new["initial_correct"] = bool(winner and grades[winner]["correct"])
    steps = rec.get("meta", {}).get("anytime", [])
    if len(steps) != len(new["anytime"]):
        raise ValueError(f"{item}: anytime length differs between the record and the graded row")
    for k, step in enumerate(steps):
        cid = step.get("best_candidate")
        new["anytime"][k]["correct"] = bool(cid in grades and grades[cid]["correct"])
    final_id = rec.get("final_id")
    if isinstance(row.get("final_correct"), float):          # scripts/v8_fresh.process
        new["final_correct"] = float(new["anytime"][-1]["correct"]) if new["anytime"] else 0.0
    else:
        new["final_correct"] = bool(final_id and grades[final_id]["correct"])
    if "strict_final_correct" in new:
        new["strict_final_correct"] = bool(grades[final_id]["strict_correct"] if grades[final_id]["strict_correct"]
                                           is not None else grades[final_id]["correct"]) if final_id else False
    stage0 = list(rec["stage0"])
    tool_ids = [c for c in rec.get("meta", {}).get("stage0_tool", []) if c in by_id]
    new["covered"] = any(grades[c]["correct"] for c in stage0)
    if "covered_with_tool" in new:
        new["covered_with_tool"] = any(grades[c]["correct"] for c in stage0 + tool_ids)
    new["pool_covered"] = any(g["correct"] for g in grades.values())
    new["stage0_correct"] = {str(by_id[c]["member"]): grades[c]["correct"] for c in stage0}
    return new


def fix_baseline(row, agent, fmt, grade, cluster):
    """The row as the baseline graders compute it (scripts/v6_followup.grade_baseline, v7_parity.grade,
    v8_parity.grade, v8_fresh.grade) from re-graded answers."""
    item = row["item_id"]
    new = copy.deepcopy(row)
    agent = agent or {}

    def correct(a):
        return bool(a) and grade(item, a)
    for s in new.get("samples") or []:
        s["correct"] = correct(s.get("answer"))
    members = agent.get("stage0_answers")
    program = new.get("program_answer", agent.get("program_answer"))
    if "program_correct" in new:
        new["program_correct"] = bool(program) and correct(program)
    if "stage0_correct" in new and members is not None:
        new["stage0_correct"] = [correct(a) for a in members]
    pool = list(members or []) + ([program] if program else [])
    if "usc_answer" in new:
        chosen = agent.get("chosen_answer") if agent.get("parsed") else majority(pool, fmt, cluster)
        new["usc_answer"], new["usc_correct"] = chosen, correct(chosen)
        if "final_correct" in new:
            new["final_correct"] = float(new["usc_correct"])
    elif "moa_answer" in new:
        chosen = agent["calls"][0]["answer"] or majority(pool, fmt, cluster)
        new["moa_answer"], new["moa_correct"] = chosen, correct(chosen)
        if "final_correct" in new:
            new["final_correct"] = float(new["moa_correct"])
    elif "final_correct" in new:                             # SC (sc_best) and debate: plurality over the samples
        s = new["samples"]
        new["final_correct"] = float(plurality([x.get("answer") for x in s], [x["correct"] for x in s], fmt, cluster))
    return new


def _member_stage0(rec):
    """The members' stage-0 candidates in run_mech's order (the program's candidate excluded)."""
    return [c for c in rec["stage0_candidates"] if c["id"] != "s0-tool"]


def fix_mech(row, rec, grade):
    """The hint trial's row as scripts/v6_followup.grade_mech computes it from re-graded answers, with the stage-0
    member grades as run_mech computes them (the run stored them in the agent record and grade_mech copied them)."""
    item = row["item_id"]
    new = copy.deepcopy(row)
    new["stage0_member_correct"] = [bool(_valid(c) and grade(item, c.get("answer"))) for c in _member_stage0(rec)]
    new["stage0_correct"] = grade(item, (rec.get("stage0") or {}).get("best_answer"))
    if len(rec["arms"]) != len(new["arms"]):
        raise ValueError(f"{item}: the record and the graded row have different arms")
    for g, branch in zip(new["arms"], rec["arms"]):
        cands = branch["new_candidates"]
        if g["arm"] != branch["arm"] or g["new_answers"] != [c.get("answer") for c in cands]:
            raise ValueError(f"{item}: arm {g['arm']} does not match its record")
        g["new_correct"] = [bool(_valid(c) and grade(item, c.get("answer"))) for c in cands]
        g["post_correct"] = grade(item, (branch.get("post") or {}).get("best_answer"))
    return new


def fix_dense(row, rec, grade):
    """The dense trial's row as scripts/v6_followup.grade_dense computes it from re-graded answers."""
    item = row["item_id"]
    new = copy.deepcopy(row)
    new["retry_correct"] = [grade(item, a) for a in rec["retry_answers"]]
    new["hint_correct"] = [grade(item, h["answer"]) if h["delivered"] else None for h in rec["hints"]]
    return new


def trial_answers(kind, rec):
    """Graded answers in one trial record: stage-0 member answers and every arm's new answers (hint trial); retries
    and delivered hints (dense trial)."""
    if kind == "mech":
        return len(_member_stage0(rec)) + sum(len(b["new_candidates"]) for b in rec["arms"])
    return len(rec["retry_answers"]) + sum(1 for h in rec["hints"] if h["delivered"])


def diff(old, new, prefix=""):
    """Paths (a.b[3].c) whose values differ between two JSON values."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new), key=str):
            out += diff(old.get(k), new.get(k), f"{prefix}.{k}" if prefix else str(k))
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        out = []
        for i, (a, b) in enumerate(zip(old, new)):
            out += diff(a, b, f"{prefix}[{i}]")
        return out
    if old != new or type(old) is not type(new):
        return [(prefix, old, new)]
    return []


def graded_files(programs):
    for prog in programs:
        for gdir in sorted((RUNS / prog).rglob("graded")):
            if gdir.is_dir():
                for f in sorted(gdir.glob("*.json")):
                    yield f


def row_kind(row):
    if "candidate_grades" in row and "anytime" in row:
        return "mathmage"
    if "samples" in row and ("method" in row or "job" in row):
        return "baseline"
    if row.get("job") == "mech" and "arms" in row:
        return "mech"
    if row.get("job") == "dense" and "retry_correct" in row:
        return "dense"
    return "other"


def _trial_grade_path(path):
    """A per-answer grade of the hint or dense trial (arms[3].new_correct[0], stage0_member_correct[2], ...)."""
    return re.fullmatch(r"(arms\[\d+\]\.new_correct|stage0_member_correct|retry_correct|hint_correct)\[\d+\]",
                        path) is not None


# ----------------------------------------------------------------------------- commands
def cmd_hang(args):
    guard = _standalone_guard()
    eq = guard.EQ
    if args.strings:                                         # a candidate list (e.g. every answer an earlier memo
        strings = set(json.loads(Path(args.strings).read_text(encoding="utf-8")))   # marked pathological)
        files = []
    else:
        strings = set(Vaults().gold.values())
        files = graded_files(args.programs)
    for f in files:
        row = json.loads(f.read_text(encoding="utf-8"))
        for g in (row.get("candidate_grades") or {}).values():
            strings.add(g.get("extracted"))
        for s in row.get("samples") or []:
            strings.add(s.get("answer"))
        for k in ("program_answer", "usc_answer", "moa_answer"):
            strings.add(row.get(k))
        agent = f.parent.parent / "agent" / f.name
        if agent.exists() and row_kind(row) == "baseline":
            a = json.loads(agent.read_text(encoding="utf-8"))
            strings.update(a.get("stage0_answers") or [])
    cleaned = sorted({eq.clean_answer(s) for s in strings if isinstance(s, str) and s} - {"", None})
    print(f"testing the parse of {len(cleaned)} distinct cleaned answers, one at a time", flush=True)
    child = guard.GradingChild()
    child.SPARES = 1
    hang, slow_falsy, slow_truthy = [], [], []
    for i, s in enumerate(cleaned):
        for _ in range(3):
            started = time.monotonic()
            result, status = child.request({"parse": s}, HANG_DEADLINE_S)
            elapsed = time.monotonic() - started
            if status != "pipe":
                break
        if status == "deadline":
            hang.append(s)
            print(f"  parse cannot finish: {s[:100]!r}", flush=True)
        elif elapsed > 1.0:
            (slow_truthy if result else slow_falsy).append([s, round(elapsed, 2)])
            print(f"  slow parse ({elapsed:.1f} s, {'truthy' if result else 'falsy'}): {s[:100]!r}", flush=True)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(cleaned)}", flush=True)
    # Amendment 59's test, run unloaded: an answer whose comparison with the plain partner "0" (either direction)
    # runs past 30 s forces an exact evaluation that cannot finish (a power tower).
    towers = []
    if args.strings:
        for s in cleaned:
            if s in hang:
                continue
            for g, p in (("0", s), (s, "0")):
                result, status = child.request({"g": g, "p": p}, TOWER_TEST_S)
                if status == "deadline":
                    towers.append(s)
                    print(f"  tower: {s[:100]!r}", flush=True)
                    break
    child.shutdown()
    AUDIT.mkdir(parents=True, exist_ok=True)
    # Both lists have a falsy frozen parse (past the deadline, or the frozen 5 s timeout's None), so a pair with either
    # answer is False once the cleaned answers differ; robust_exact_correct skips the child for them.
    HANG_FILE.write_text(json.dumps({"deadline_s": HANG_DEADLINE_S, "tested": len(cleaned),
                                     "hang": hang + [s for s, _ in slow_falsy], "parse_deadline": hang,
                                     "slow_falsy": slow_falsy, "slow_truthy": slow_truthy,
                                     "tower_test_s": TOWER_TEST_S, "towers": towers,
                                     "not_towers": [s for s in cleaned if s not in towers and s not in hang]},
                                    indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(hang)} answers whose parse cannot finish; {len(slow_falsy)} slow and falsy; "
          f"{len(slow_truthy)} slow and truthy; {len(towers)} towers")


def cmd_build(args):
    """Re-grade one or more programs into AUDIT/parts/<programs>/ (merge combines the parts). Programs can be built
    in separate processes: each holds one grading child, so three builds still leave most cores idle."""
    guard = install(_standalone_guard(), overlay=False)
    eq = guard.EQ
    vaults = Vaults()
    grade = Grader(guard, vaults)
    part = AUDIT / "parts" / "+".join(args.programs)
    part.mkdir(parents=True, exist_ok=True)
    for path in [GRADES_FILE] + sorted((AUDIT / "parts").glob("*/grades.json")):
        grade.memo.update({(i, a): bool(r) for i, a, r in _load_json(path, {}).get("grades", [])})
    from mathmage.grading.equiv import cluster
    overlay, counts, log = {}, defaultdict(Counter), []
    started = time.time()
    for n, f in enumerate(graded_files(args.programs)):
        rel = f.relative_to(RUNS).as_posix()
        job = rel.rsplit("/graded/", 1)[0]
        row = json.loads(f.read_text(encoding="utf-8"))
        kind = row_kind(row)
        counts[job][f"rows:{kind}"] += 1
        if kind == "other":
            continue
        fmt = vaults.formats[row["item_id"]]
        agent_path = f.parent.parent / "agent" / f.name
        agent = json.loads(agent_path.read_text(encoding="utf-8")) if agent_path.exists() else None
        if kind in ("mech", "dense"):
            if agent is None:
                raise FileNotFoundError(agent_path)
            new = (fix_mech if kind == "mech" else fix_dense)(row, agent, grade)
            counts[job]["answers"] += trial_answers(kind, agent)
        elif kind == "mathmage":
            if agent is None:
                raise FileNotFoundError(agent_path)
            record = agent if "candidates" in agent else agent.get("result")    # the ZPD pilots nest the run
            if not record or "candidates" not in record:
                raise ValueError(f"{agent_path}: no candidates in the record")
            new = fix_mathmage(row, record, fmt, grade, eq)
        else:
            new = fix_baseline(row, agent, fmt, grade, cluster)
        changes = diff(row, new)
        if changes:
            overlay[rel] = new
            counts[job]["rows changed"] += 1
            for path, old, value in changes:
                field = path.split("[")[0].split(".")[0]
                if (path.endswith(".correct") or path.endswith("_correct") or path == "final_correct"
                        or _trial_grade_path(path)):
                    direction = "F->T" if (not old and value) else ("T->F" if (old and not value) else "value")
                else:
                    direction = "value"
                counts[job][f"{field}:{direction}"] += 1
                log.append({"file": rel, "item_id": row["item_id"], "seed": row.get("seed"), "path": path,
                            "recorded": old, "regraded": value})
        if (n + 1) % 1000 == 0:
            print(f"  {n + 1} rows, {len(overlay)} changed, {len(grade.memo)} grades, {time.time() - started:.0f} s; "
                  f"{dict(STATS)}", flush=True)
            _save_grades(grade, part / "grades.json")
    _save_grades(grade, part / "grades.json")
    (part / "overlay.json").write_text(json.dumps({"programs": list(args.programs), "rows": overlay},
                                                  ensure_ascii=False), encoding="utf-8")
    with open(part / "changes.jsonl", "w", encoding="utf-8") as fh:
        for entry in log:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    # Comparisons that ran past the deadline (or slowly) in this unloaded process are kept, so analyses replay them
    # instead of waiting again.
    pairs = {}
    for line in (RUNTIME_LOG.read_text(encoding="utf-8").splitlines() if RUNTIME_LOG.exists() else []):
        e = json.loads(line)
        if e.get("pid") == os.getpid():
            pairs[(e["gold"], e["pred"])] = bool(e["result"])
    (part / "summary.json").write_text(json.dumps({
        "stats": dict(STATS), "elapsed_s": round(time.time() - started), "slow_pairs": [[a, b, r] for (a, b), r in
                                                                                       sorted(pairs.items())],
        "jobs": {job: dict(c) for job, c in sorted(counts.items())}}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"rows changed": len(overlay), "slow pairs kept": len(pairs), "stats": dict(STATS)}, indent=1))
    _STATE["child"].shutdown()


def cmd_merge(args):
    """Combine every part into overlay.json, changes.jsonl, grades.json, slow_pairs.json and summary.json."""
    parts = sorted(p for p in (AUDIT / "parts").iterdir() if (p / "summary.json").exists())
    rows, grades, slow, jobs, stats = {}, {}, {}, {}, Counter()
    with open(CHANGES_FILE, "w", encoding="utf-8") as out:
        for p in parts:
            rows.update(json.loads((p / "overlay.json").read_text(encoding="utf-8"))["rows"])
            out.write((p / "changes.jsonl").read_text(encoding="utf-8"))
            for i, a, r in json.loads((p / "grades.json").read_text(encoding="utf-8"))["grades"]:
                if grades.setdefault((i, a), r) != r:
                    raise ValueError(f"parts disagree on the grade of {a!r} for {i}")
            s = json.loads((p / "summary.json").read_text(encoding="utf-8"))
            slow.update({(a, b): r for a, b, r in s["slow_pairs"]})
            jobs.update(s["jobs"])
            stats.update(s["stats"])
    OVERLAY_FILE.write_text(json.dumps({"created": time.strftime("%Y-%m-%d"), "parts": [p.name for p in parts],
                                        "rows": rows}, ensure_ascii=False), encoding="utf-8")
    _save_grades(grades, GRADES_FILE)
    SLOW_FILE.write_text(json.dumps({"deadline_s": DEADLINE_S, "pairs": [[a, b, r] for (a, b), r in sorted(
        slow.items())]}, indent=1, ensure_ascii=False), encoding="utf-8")
    (AUDIT / "summary.json").write_text(json.dumps({"stats": dict(stats), "jobs": jobs}, indent=1), encoding="utf-8")
    print(f"merged {len(parts)} parts: {len(rows)} rows changed, {len(grades)} grades, {len(slow)} slow pairs")


def _save_grades(grade, path):
    memo = grade.memo if isinstance(grade, Grader) else grade
    AUDIT.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"grader": "mathmage.grading.verify.grade_answer via robust_exact_correct",
                                      "grades": [[i, a, r] for (i, a), r in sorted(memo.items())]},
                                     ensure_ascii=False), encoding="utf-8")


def wave_of(job):
    """The paper's name for the wave or follow-up a job belongs to (MathMage-R, never reported, kept apart)."""
    prog, name = job.split("/", 1)[0], job.rsplit("/", 1)[-1]
    if prog in ("program_open", "program_v3", "program_v4", "program_v5"):
        return "waves 1-3"
    if prog == "program_v6":
        return "MathMage-R" if name in ("fresh_r", "dev_r") else "wave 4"
    if prog == "program_v7":
        return "parity I"
    return "wave 5" if name.startswith(("v8b_", "v8c_")) else "parity II"


def cmd_report(args):
    """Per-job changes, then per wave: answers re-graded (counted by the independent re-grade of the same rows,
    grading_audit/independent), grades changed in each direction (an infinite answer to a finite problem counted
    apart), fallback answers re-chosen, and graded runs whose outcome changed."""
    s = _load_json(AUDIT / "summary.json", {})
    for job, c in s.get("jobs", {}).items():
        changed = {k: v for k, v in c.items() if not k.startswith("rows:")}
        if changed:
            print(f"{job:42s} {changed}")
    print(s.get("stats"))
    answers, counted = Counter(), set()
    for path in sorted((AUDIT / "independent").glob("regrade_*.json")):
        for job, c in _load_json(path, {}).get("jobs", {}).items():
            answers[wave_of(job)] += c.get("answers", 0)
            if c.get("answers"):
                counted.add(job)
    for job, c in s.get("jobs", {}).items():                 # trial answers the independent re-grade did not count
        if c.get("answers") and job not in counted:
            answers[wave_of(job)] += c["answers"]
    rows = _load_json(OVERLAY_FILE, {}).get("rows", {})
    flips, outcome = defaultdict(Counter), defaultdict(set)

    def record_of(rel):                                      # the agent record beside a trial's graded row
        return json.loads((RUNS / rel.replace("/graded/", "/agent/")).read_text(encoding="utf-8"))
    for line in CHANGES_FILE.read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        job = c["file"].rsplit("/graded/", 1)[0]
        wave, p, row = wave_of(job), c["path"], rows[c["file"]]
        trial = re.fullmatch(r"arms\[(\d+)\]\.new_correct\[(\d+)\]", p)
        listed = re.fullmatch(r"(stage0_member_correct|retry_correct|hint_correct)\[(\d+)\]", p)
        if trial:
            answer = row["arms"][int(trial.group(1))]["new_answers"][int(trial.group(2))]
        elif listed:
            rec, index = record_of(c["file"]), int(listed.group(2))
            answer = {"stage0_member_correct": lambda: _member_stage0(rec)[index].get("answer"),
                      "retry_correct": lambda: rec["retry_answers"][index],
                      "hint_correct": lambda: rec["hints"][index]["answer"]}[listed.group(1)]()
        elif row_kind(row) == "mech" and (p == "stage0_correct" or p.endswith(".post_correct")):
            outcome[wave].add(c["file"])                     # a decision of the trial, not an answer
            continue
        elif p.startswith("candidate_grades.") and p.endswith(".correct"):
            answer = row["candidate_grades"][p[len("candidate_grades."):-len(".correct")]]["extracted"]
        elif p.startswith("samples[") and p.endswith(".correct"):
            answer = row["samples"][int(p[len("samples["):p.index("]")])].get("answer")
        elif p in ("program_correct", "usc_correct", "moa_correct"):
            answer = row.get(p[:-len("_correct")] + "_answer")
        elif p in ("usc_answer", "moa_answer"):
            flips[wave]["fallback answer re-chosen"] += 1
            continue
        else:
            if p == "final_correct" or p.startswith("anytime[") or p in ("initial_correct",):
                outcome[wave].add(c["file"])
            continue
        if p in ("usc_correct", "moa_correct"):
            outcome[wave].add(c["file"])
        if c["regraded"]:
            flips[wave]["wrong -> right"] += 1
        elif _names_infinity(answer):
            flips[wave]["right -> wrong (infinite answer)"] += 1
        else:
            flips[wave]["right -> wrong (re-chosen answer)"] += 1
    report = {}
    print(f"\n{'wave':12s} {'answers':>8s} {'W->R':>6s} {'R->W inf':>9s} {'R->W other':>10s} {'re-chosen':>9s} "
          f"{'rows changed':>12s} {'outcomes changed':>16s}")
    for wave in ("waves 1-3", "wave 4", "parity I", "parity II", "wave 5", "MathMage-R"):
        f = flips[wave]
        changed = sum(1 for rel in rows if wave_of(rel.rsplit("/graded/", 1)[0]) == wave)
        report[wave] = {"answers": answers[wave], **f, "rows changed": changed, "outcomes changed": len(outcome[wave])}
        print(f"{wave:12s} {answers[wave]:8d} {f['wrong -> right']:6d} {f['right -> wrong (infinite answer)']:9d} "
              f"{f['right -> wrong (re-chosen answer)']:10d} {f['fallback answer re-chosen']:9d} {changed:12d} "
              f"{len(outcome[wave]):16d}")
    (AUDIT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["hang", "build", "merge", "report"])
    parser.add_argument("--programs", default=",".join(PROGRAMS))
    parser.add_argument("--strings", default=None, help="hang: test only the answers in this JSON list")
    args = parser.parse_args()
    args.programs = tuple(p for p in args.programs.split(",") if p)
    {"hang": cmd_hang, "build": cmd_build, "merge": cmd_merge, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
