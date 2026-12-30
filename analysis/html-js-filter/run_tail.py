"""Run the offline tail-check analysis from the replay and the pinned lens files."""
import subprocess
import sys

from weights import ROOT, QSA, initialize


if __name__ == "__main__":
    # Restrict network reads to the checkpoint's required data ranges.
    initialize(QSA+[16,18,20,21,22,24,25,26], include_head=False, routers=[16,18,24])
    for name in ("writes","lens","experts","paths","sensitivity","bridge","donors","copy"):
        subprocess.run([sys.executable, "-B", f"tail_{name}.py"], cwd=ROOT, check=True)
