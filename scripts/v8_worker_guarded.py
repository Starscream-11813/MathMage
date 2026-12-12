"""Grading guard for the v8a parity workers (library for scripts/v8_parity.py; no new API behaviour).

A copy of scripts/v6_worker_guarded.py whose only difference is the package binding. That guard binds
lanes/open_weight for every package other than sat26, which is right for the open roster but wrong for the published
SAT-style team: the SAT-style team (o3-mini low, Claude Haiku 4.5, DeepSeek-V3) runs under the repository-root
``mathmage`` package, whose llm/openrouter.py, llm/types.py, paths.py and runner.py differ from the lane copy's (the
lane copy would fail the SAT artifact validation and give DeepSeek-V3 a fallback provider). Here ``--package main``
binds the repository root and ``--package lane`` binds lanes/open_weight.

As in v6/v7, the frozen exact_correct runs, unchanged, in a persistent child process (scripts/v6_grading_child.py,
given the bound package root), which is killed and restarted when a call exceeds a hard deadline; the call then
returns False, the value the frozen helper returns on timeout. Every comparison that finishes within the deadline
returns exactly what the frozen code returns. Amendments 58, 59, 62-64 of the fourth wave (parse test, pathological
answers, short deadline, disk memo) are kept verbatim. The disk memo (program_v6/grading_memo.json) was computed
with the lane copies' grading code; it is loaded only if the bound package's mathmage/grading files are
byte-identical to lanes/open_weight's (they are for both packages; the check guards against future drift).

    (no command line; scripts/v8_parity.py loads this module and calls install())
"""
import hashlib
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGE = sys.argv[sys.argv.index("--package") + 1] if "--package" in sys.argv else "lane"
ROOTS = {"main": REPO, "lane": REPO / "lanes" / "open_weight"}
if PACKAGE not in ROOTS:
    raise SystemExit("--package must be lane or main")
ROOT = ROOTS[PACKAGE]
DEADLINE_S = 30.0         # the frozen math_verify timeout is 8 s, and exact_correct adds one numeric check
RESTART_AFTER_S = 8.0     # a call this slow may leave a runaway thread in the child, so the child is replaced

sys.path.insert(0, str(ROOT))
import mathmage.grading.equiv as EQ  # noqa: E402  (binds the package copy that the v4/v5 helpers then use)
import mathmage.grading.verify as VERIFY  # noqa: E402

if Path(EQ.__file__).resolve().parents[2] != ROOT.resolve():
    raise SystemExit(f"mathmage did not bind {ROOT}; another copy was imported first")


class GradingChild:
    SPARES = 8                                   # warm replacements kept ready, so repeated kills cost no start-up

    def __init__(self):
        self.lock = threading.Lock()
        self.proc, self.replies, self.counter = None, None, 0
        self.stats = {"calls": 0, "killed": 0, "restarted": 0}
        self.spares, self.spare_lock, self.spare_pending = [], threading.Lock(), 0

    def _spawn(self):
        proc = subprocess.Popen([sys.executable, "-u", str(REPO / "scripts" / "v6_grading_child.py"), str(ROOT)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, encoding="utf-8", bufsize=1,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        replies = queue.Queue()
        threading.Thread(target=self._read, args=(proc, replies), daemon=True).start()
        return proc, replies

    def _make_spare(self):
        """Start and warm (imports done) replacement children in the background, up to SPARES of them."""
        with self.spare_lock:
            wanted = self.SPARES - len(self.spares) - self.spare_pending
            self.spare_pending += max(0, wanted)

        def build():
            proc, replies = self._spawn()
            try:
                proc.stdin.write(json.dumps({"i": 0, "g": "1", "p": "2"}) + "\n")
                proc.stdin.flush()
                replies.get(timeout=60)
            except (OSError, queue.Empty):
                proc.kill()
                proc = None
            with self.spare_lock:
                self.spare_pending -= 1
                if proc is not None:
                    self.spares.append((proc, replies))
        for _ in range(max(0, wanted)):
            threading.Thread(target=build, daemon=True).start()

    def _start(self):
        spare = None
        with self.spare_lock:
            while self.spares and spare is None:
                candidate = self.spares.pop(0)
                spare = candidate if candidate[0].poll() is None else None
        if spare is not None:
            self.proc, self.replies = spare
        else:
            self.proc, self.replies = self._spawn()
        self._make_spare()

    @staticmethod
    def _read(proc, replies):
        for line in proc.stdout:
            replies.put(line)

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
            self.proc = None

    def shutdown(self):
        self.stop()
        with self.spare_lock:
            spares, self.spares = self.spares, []
        for proc, _ in spares:
            try:
                proc.kill()
            except OSError:
                pass

    def ask(self, gold, pred):
        return self.ask_with_reason(gold, pred)[0]

    def ask_with_reason(self, gold, pred):
        """(result, deterministic): deterministic is False only when the pipe itself failed."""
        if pred is None:                       # the frozen helper's first test
            return False, True
        result, status = self.request({"g": gold, "p": pred}, DEADLINE_S)
        return result, status != "pipe"

    def request(self, payload, deadline):
        """(result, status) with status 'ok', 'deadline' (child killed: the frozen timeout value) or 'pipe'."""
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.counter += 1
            self.stats["calls"] += 1
            started = time.monotonic()
            try:
                self.proc.stdin.write(json.dumps({"i": self.counter, **payload}) + "\n")
                self.proc.stdin.flush()
                while True:
                    reply = json.loads(self.replies.get(timeout=max(.01, deadline - (time.monotonic() - started))))
                    if reply["i"] == self.counter:
                        result = bool(reply["r"])
                        break
            except queue.Empty:
                self.stop()
                self.stats["killed"] += 1
                return False, "deadline"
            except (OSError, ValueError):
                self.stop()
                self.stats["killed"] += 1
                return False, "pipe"
            if time.monotonic() - started > RESTART_AFTER_S:
                self.stop()
                self.stats["restarted"] += 1
            return result, "ok"


CHILD = GradingChild()
FROZEN_EXACT_CORRECT = EQ.exact_correct
# v6 amendment (2026-10-24 23:20 UTC): outcomes are memoized per process, so each distinct pair is evaluated once.
_MEMO, _MEMO_LOCK = {}, threading.Lock()

# v6 amendment 58: the parse result is tested once per cleaned answer, in its own child, and kept here.
PARSE_DEADLINE_S = 6.0
PARSE_CHILD = GradingChild()
_PARSE_MEMO = {}


def parse_ok(s):
    """Whether the frozen mv_parse(s) is truthy (False past its timeout); None if the test itself failed."""
    with _MEMO_LOCK:
        if s in _PARSE_MEMO:
            return _PARSE_MEMO[s]
    result, status = PARSE_CHILD.request({"parse": s}, PARSE_DEADLINE_S)
    if status == "pipe":
        return None
    ok = result if status == "ok" else False
    with _MEMO_LOCK:
        _PARSE_MEMO[s] = ok
    return ok


def parse_shortcut(gold, pred):
    """True when the frozen exact_correct(gold, pred) is False because one cleaned answer does not parse."""
    if pred is None:
        return False
    g, p = EQ.clean_answer(gold), EQ.clean_answer(pred)
    if not g or not p or g == p:
        return False
    if parse_ok(g) is False:
        return True
    return not EQ._DECIMAL_RE.fullmatch(p.replace(" ", "")) and parse_ok(p) is False


# v6 amendments 59, 62, 63: pairs with a known pathological answer get a short deadline.
SHORT_DEADLINE_S = 0.75
_KIND = {}


def _grading_digest(root):
    """sha256 of the package copy's mathmage/grading sources (the code exact_correct depends on)."""
    h = hashlib.sha256()
    for path in sorted((root / "mathmage" / "grading").glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


# v6 amendment 64: results precomputed under the same rules are loaded at start-up, if the grading code that
# produced them (the lane copies') is byte-identical to the bound package's.
_DISK_MEMO = REPO / "runs" / "live_20261018" / "program_v6" / "grading_memo.json"
MEMO_SOUND = _grading_digest(ROOT) == _grading_digest(REPO / "lanes" / "open_weight")
MEMO_LOADED = False
if _DISK_MEMO.exists() and MEMO_SOUND:
    try:
        _disk = json.loads(_DISK_MEMO.read_text(encoding="utf-8"))
        _MEMO.update({(a, b): bool(r) for a, b, r in _disk.get("pairs", [])})
        _KIND.update({s: "pathological" for s in _disk.get("pathological", [])})
        MEMO_LOADED = True
    except (OSError, ValueError):
        pass


def classify(s):
    """'pathological' or 'normal' (cached): whether the frozen check hangs against the plain partner '0'."""
    with _MEMO_LOCK:
        if s in _KIND:
            return _KIND[s]
    kind = "normal"
    for g, p in (("0", s), (s, "0")):
        if CHILD.request({"g": g, "p": p}, DEADLINE_S)[1] == "deadline":
            kind = "pathological"
            break
    with _MEMO_LOCK:
        _KIND[s] = kind
    return kind


def guarded_exact_correct(gold, pred):
    key = (gold, pred)
    with _MEMO_LOCK:
        if key in _MEMO:
            return _MEMO[key]
    if pred is None:                           # the frozen helper's first test
        return False
    if parse_shortcut(gold, pred):
        with _MEMO_LOCK:
            _MEMO[key] = False
        return False
    known = _KIND.get(gold) == "pathological" or _KIND.get(pred) == "pathological"
    result, status = CHILD.request({"g": gold, "p": pred}, SHORT_DEADLINE_S if known else DEADLINE_S)
    if status == "deadline" and not known:
        with _MEMO_LOCK:
            for s in (gold, pred):
                _KIND[s] = "pathological"
    deterministic = status != "pipe"
    if deterministic:
        with _MEMO_LOCK:
            _MEMO[key] = result
    return result


def install():
    EQ.exact_correct = guarded_exact_correct
    VERIFY.exact_correct = guarded_exact_correct
