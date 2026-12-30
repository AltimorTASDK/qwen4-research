"""Recreate lookahead and attention interventions, using the existing local replay."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for step in (
        "weights",
        "lens",
        "rollout",
        "holdout",
        "branches",
        "handoff",
        "cross",
        "values",
        "paths",
        "gate",
        "scan",
        "rule",
        "verify",
        "binding",
        "effect",
        "post",
        "checks",
    ):
        args = [sys.executable, "-B", f"forecast_{step}.py"]
        if step == "checks":
            args.append("--isolate")
        print(step, flush=True)
        subprocess.run(args, cwd=root, check=True)
