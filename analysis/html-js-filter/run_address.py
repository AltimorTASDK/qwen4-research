"""Recreate the local interventions. Run from the analysis directory."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for f in [
        "forecast_weights",
        "address",
        "address_split",
        "address_sources",
        "address_origin",
        "address_precision",
        "address_weights",
        "address_patch",
        "address_controls",
        "address_backbone",
        "address_protect",
        "address_checks",
    ]:
        print(f, flush=True)
        subprocess.run([sys.executable, "-B", f + ".py"], cwd=root, check=True)
