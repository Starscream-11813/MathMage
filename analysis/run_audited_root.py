"""Run an analysis script under the grading audit with the repository-root ``mathmage`` bound first.

    python analysis/run_audited_root.py analysis/v6_learning.py --roster sat

analysis/run_audited.py binds a lane copy of the package (through the fourth wave's guard); scripts written for the
SAT-style roster (whose runs used the root package) bind the root copy themselves and must keep it. This launcher
imports the root package before the guard, so the guard's grading child and analysis/grading_audit's robust equivalence
and re-graded rows attach to the root copy. The grading code is identical in every copy; the script then runs as
__main__ with the remaining arguments.
"""
import importlib.util
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    script, args = sys.argv[1], sys.argv[2:]
    sys.argv = [script] + args
    sys.path.insert(0, str(REPO))
    import mathmage  # noqa: F401  (the root copy, bound before the guard imports mathmage.grading)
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
