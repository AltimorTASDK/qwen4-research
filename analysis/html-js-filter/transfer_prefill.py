"""Render windows in order and spool the pre-mixer states into a bounded RAM queue."""

import json
import os
import time
from pathlib import Path

import numpy as np
import requests

RAM = Path(os.environ.get("SPOOL", "/dev/shm/scan"))
WINDOW = 196608 - 256
OVERLAP = 32768


def jobs():
    for f in sorted(
        Path("transfer").glob("[0-9]*.json"), key=lambda f: json.loads(f.read_text())["prefill"]
    ):
        row = json.loads(f.read_text())
        n = row["prefill"]
        sites = np.array([t for t in row["sites"] if t < n])
        pos = 0
        while pos < len(sites):
            start = max(0, (int(sites[pos]) - OVERLAP) // 4 * 4)
            if n <= WINDOW:
                start = 0
            end = np.searchsorted(sites, start + WINDOW)
            stop = int(sites[end - 1]) + 1
            yield dict(id=row["id"], lo=start, hi=stop, first=int(sites[pos]), count=int(end - pos))
            pos = end


def run():
    RAM.mkdir(exist_ok=True)
    url = "http://127.0.0.1:18243"
    todo = list(jobs())
    # Keep the calibration case and ordinary short prefixes intact.
    Path("jobs.json").write_text(json.dumps(todo, indent=1))
    for i, job in enumerate(todo):
        dest = RAM / f"{i}.bin"
        if dest.exists() or Path(f"out/{i}.json").exists():
            continue
        while len(list(RAM.glob("*.bin"))) >= 4:
            time.sleep(2)
        ids = np.load(f"transfer/{job['id']}.npy")[job["lo"] : job["hi"]]
        run = RAM / "current.tmp"
        with run.open("wb") as f:
            f.truncate(len(ids) * 16384)
        t = time.time()
        r = requests.post(
            url + "/generate",
            json={"input_ids": ids.tolist(), "sampling_params": {"temperature": 0, "max_new_tokens": 1}},
            timeout=900,
        )
        r.raise_for_status()
        result = r.json()
        assert result["meta_info"]["prompt_tokens"] == len(ids), str(result)[:250]
        assert run.stat().st_size == len(ids) * 16384
        a = np.memmap(run, mode="r", dtype=np.uint16).reshape(len(ids), -1)
        assert a[:, 0:16].any(axis=1).all()
        del a
        run.rename(dest)
        print(
            i, len(todo), job, round(time.time() - t, 1), round(len(ids) / (time.time() - t)), flush=True
        )


if __name__ == "__main__":
    run()
