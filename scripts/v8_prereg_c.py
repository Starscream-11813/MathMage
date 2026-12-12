"""Freeze plan_v8c.json with the frozen v8_fresh.py driver, unchanged (no API calls).

    python scripts/v8_prereg_c.py

v8_fresh.py reads its batch from the command line at import, but its prereg() collects each package's state through a
`state` subprocess that it starts without the --batch flag, so a batch-c prereg would record batch b's jobs. This
wrapper imports the driver with --batch c, replaces only that subprocess call with one that passes the flag, and runs
the driver's own prereg(). The driver file, and therefore every hash bound into plans v8b and v8c, is unchanged.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "scripts" / "v8_fresh.py"
sys.argv = [str(DRIVER), "prereg", "--batch", "c"]
spec = importlib.util.spec_from_file_location("v8_fresh", DRIVER)
V8F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V8F)
assert V8F.BATCH == "c" and V8F.PLAN_FILE == "plan_v8c.json" and V8F.P == "v8c_", (V8F.BATCH, V8F.PLAN_FILE)


def package_state(package):
    command = [sys.executable, str(DRIVER), "state", "--package", package, "--batch", "c"]
    result = subprocess.run(command, cwd=str(REPO), capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return json.loads(result.stdout.strip().splitlines()[-1])


V8F.package_state = package_state
V8F.prereg()
plan = json.loads((V8F.OUT / "plan_v8c.json").read_text(encoding="utf-8"))
jobs = {p: [(j["id"], j["n_units"]) for j in js] for p, js in plan["jobs"].items()}
assert all(j.startswith("v8c_") for js in jobs.values() for j, _ in js), jobs
print(json.dumps(jobs, indent=1))
