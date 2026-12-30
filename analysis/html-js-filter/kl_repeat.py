"""Repeat prefill to each selected position with no later tokens in the request."""

import json
import time
from pathlib import Path

import numpy as np

from kl_run import OUT, run


def select():
    # Highest divergence in each of ten distinct non-calibration files.
    best = {}
    others = []
    for f in sorted(OUT.glob("*.npy")):
        meta = json.loads(f.with_suffix(".json").read_bytes())
        i = meta["i"]
        a = np.load(f, mmap_mode="r")
        score = a[:, :2].max(1)
        if i == 23:
            for t in (25826, 27641, 27656, 27759, 27760):
                if meta["first"] <= t < meta["stop"]:
                    others.append((t, meta, a[t - meta["first"]].tolist()))
        else:
            j = int(score.argmax())
            if i not in best or score[j] > best[i][0]:
                best[i] = (float(score[j]), meta["first"] + j, meta, a[j].tolist())
    for _, t, meta, orig in sorted(best.values(), key=lambda q: -q[0])[:10]:
        yield t, meta, orig
    yield from others


def repeat():
    while not Path("done").exists():
        time.sleep(4)
    with Path("repeat.jsonl").open("w") as f:
        for t, m, r in select():
            job = dict(i=m["i"], start=m["start"], first=t, stop=t + 1)
            a, top = run(job, validate=True)
            assert len(a) == 1
            z = a[0].tolist()
            assert abs(z[6] - top[0][0]) < 1e-4
            print(m["i"], t, max(r[:2]), max(z[:2]), r[4:6], z[4:6], flush=True)
            print(
                json.dumps(dict(**job, window=m["window"], orig=r, repeat=z, server=top[0][:2])),
                file=f,
                flush=True,
            )
    Path("repeat.complete").touch()


if __name__ == "__main__":
    repeat()
