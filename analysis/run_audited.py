"""Run an analysis script under the grading audit's robust equivalence (analysis/grading_audit.py).

    python analysis/run_audited.py analysis/v8_w3_pricing.py extract --package lane

As scripts/v6_guarded.py, which it replaces for analyses: the fourth wave's guard binds the package copy named by
--package and supplies the killable grading child; analysis/grading_audit.install then routes exact_correct through
robust_exact_correct (60 s deadlines, no marking) and serves the re-graded rows of the guarded-era runs. The script
runs unchanged as __main__ with the remaining arguments.
"""
import importlib.util
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    script, args = sys.argv[1], sys.argv[2:]
    sys.argv = [script] + args                     # the guard reads --package from sys.argv
    spec = importlib.util.spec_from_file_location("v6_worker_guarded", REPO / "scripts" / "v6_worker_guarded.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    sys.path.insert(0, str(REPO / "analysis"))
    import grading_audit
    grading_audit.install(guard)
    try:
        runpy.run_path(str(Path(script).resolve()), run_name="__main__")
    finally:
        guard.CHILD.shutdown()
        guard.PARSE_CHILD.shutdown()
