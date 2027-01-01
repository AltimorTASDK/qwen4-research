"""Rebuild offline channel measurements and verify the saved live controls."""

import subprocess
import sys
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    for module in (
        "forecast_weights",
        "feature_source",
        "feature_draft",
        "feature_lexical",
        "feature_case",
        "feature_backbone",
        "feature_context",
        "feature_letters",
        "feature_checks",
    ):
        print(module, flush=True)
        if module == "feature_source":
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from weights import QSA, initialize; initialize(QSA+[25,29,33],include_head=False,routers=[39])",
                ],
                cwd=here,
                check=True,
            )
        subprocess.run([sys.executable, "-B", "-u", f"{module}.py"], cwd=here, check=True)


if __name__ == "__main__":
    main()
