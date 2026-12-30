"""Read the verified numerical results. Token offsets use zero-based input positions."""

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / ".cache"
INPUT = DATA / "kl"
if (INPUT / "jobs.json").exists():
    JOBS = json.loads((INPUT / "jobs.json").read_bytes())
else:
    with (HERE / "kl-windows.csv").open(encoding="utf8", newline="") as f:
        JOBS = [{key: int(r[key]) for key in ("i", "start", "first", "stop")} for r in csv.DictReader(f)]
with (HERE / "transfer-inventory.csv").open(encoding="utf-8") as f:
    INVENTORY = list(csv.DictReader(f))
COLUMNS = (
    "forward reverse base_lp edit_lp base_top edit_top base_max edit_max "
    "base_at_edit edit_at_base gain fp32_fwd fp32_rev fp32_base fp32_edit fp32_nll"
).split()
STEP = 16


def packed(start):
    return DATA / f"group-{start:03}.npz"


def windows(start, stop=None):
    stop = min(len(JOBS), start + STEP) if stop is None else stop
    with zipfile.ZipFile(packed(start // STEP * STEP)) as archive:
        for j in range(start, stop):
            job = JOBS[j]
            meta = json.loads(archive.read(f"{j}.json"))
            assert meta["window"] == j and all(meta[k] == v for k, v in job.items())
            with archive.open(f"{j}.npy") as f:
                a = np.lib.format.read_array(f, allow_pickle=False)
            assert a.shape == (len(COLUMNS), job["stop"] - job["first"]) and a.dtype == np.float32
            assert hashlib.sha256(a.T.tobytes()).hexdigest() == meta["sha256"]
            assert np.isfinite(a[:, :-1]).all()
            eof = job["stop"] == int(INVENTORY[job["i"]]["tokens"])
            assert np.array_equal(np.flatnonzero(~np.isfinite(a[:, -1])), [2, 3, 15] if eof else [])
            assert np.min(a[[0, 1, 11, 12]]) >= -1e-5
            assert (a[4] != a[5]).sum() == meta["flips"] and (a[:2].max(0) >= 0.1).sum() == meta["flags"]
            yield j, meta, a


def lookup(i, t):
    j = next(j for j, v in enumerate(JOBS) if v["i"] == i and v["first"] <= t < v["stop"])
    _, meta, a = next(windows(j, j + 1))
    print(INVENTORY[i]["task"], "source token", t, "window", j, "starts", meta["start"])
    for key, val in zip(COLUMNS, a[:, t - meta["first"]]):
        print(key, float(val))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        lookup(int(sys.argv[1]), int(sys.argv[2]))
    else:
        for group in [int(sys.argv[1])] if len(sys.argv) > 1 else range(0, len(JOBS), STEP):
            counts = [r["n"] for _, r, _ in windows(group)]
            print(group, len(counts), sum(counts), "rows verified")
