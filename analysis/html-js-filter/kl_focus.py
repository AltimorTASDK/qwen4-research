"""Check the largest assistant-only shifts on new prefills ending at the affected source."""

import json
import time
from pathlib import Path

import numpy as np

from kl_run import OUT, run


def assistant(ids):
    body = np.zeros(len(ids), dtype=bool)
    for a, b in zip(np.flatnonzero(ids == 248045), np.flatnonzero(ids == 248046)):
        if ids[a + 1] == 74455:
            body[a + 4 : b] = True
    body[ids == 248069] = False
    return np.r_[body[1:], False]


def cases():
    best = {}
    seen = {(v["i"], v["first"]) for v in map(json.loads, Path("repeat.jsonl").read_text().splitlines())}
    masks = {}
    for f in OUT.glob("*.npy"):
        m = json.loads(f.with_suffix(".json").read_bytes())
        i = m["i"]
        if i not in masks:
            masks[i] = assistant(np.load(f"kl/{i}.npy"))
        a = np.load(f, mmap_mode="r")
        s = a[:, :2].max(1) * masks[i][m["first"] : m["stop"]]
        if i == 23:
            if m["first"] <= 27782 < m["stop"]:
                yield m, 27782, a[27782 - m["first"]].tolist()
            continue
        for k in np.argsort(-s)[:2]:
            t = int(m["first"] + k)
            if (i, t) in seen:
                continue
            if i not in best or s[k] > best[i][0]:
                best[i] = (float(s[k]), m, t, a[k].tolist())
    for _, meta, t, r in sorted(best.values(), key=lambda x: -x[0])[:10]:
        yield meta, t, r


if __name__ == "__main__":
    while not Path("repeat.complete").exists():
        time.sleep(3)
    with open("focus.jsonl", "w") as f:
        for m, t, r in cases():
            job = dict(i=m["i"], start=m["start"], first=t, stop=t + 1)
            a, top = run(job, validate=True)
            assert len(a) == 1
            z = a[0].tolist()
            print(m["i"], t, max(r[:2]), max(z[:2]), r[4:6], z[4:6], flush=True)
            print(
                json.dumps(dict(**job, window=m["window"], orig=r, repeat=z, server=top[0][:2])),
                file=f,
                flush=True,
            )
    Path("focus.complete").touch()
