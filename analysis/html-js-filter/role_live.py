"""Paired next-token behavior and controlled attention output/query swaps."""

import csv
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path("/root/scan")
TASKS = json.loads((ROOT / "roles.json").read_text())
IDS = {tuple(t["meta"]): j for j, t in enumerate(TASKS)}
assert len(TASKS) == len(IDS)
SESSION = requests.Session()


def idx(f, flip, order, role, cue, shape="000", where="near"):
    return IDS[(f, flip, order, role, cue, shape, where)]


def trial(i, mode="plain", donor=None, layers=None, span=(-1, 0), heads=None, vector=None, scale=1):
    r = TASKS[i]
    cfg = dict(
        id=i,
        n=len(r["ids"]),
        names=r["names"],
        mode=mode,
        donor=donor,
        layers=layers,
        range=span,
        heads=heads,
    )
    if vector:
        cfg.update(vector=vector, scale=scale)
    job = ROOT / "request.json"
    out = ROOT / "decision.json"
    out.unlink(missing_ok=True)
    job.write_text(json.dumps(cfg))
    try:
        resp = SESSION.post(
            "http://127.0.0.1:18243/generate",
            json=dict(input_ids=r["ids"], sampling_params=dict(temperature=0, max_new_tokens=1)),
            timeout=150,
        )
        resp.raise_for_status()
    finally:
        job.unlink(missing_ok=True)
    h, a, b, ph, pa, pb, y = json.loads(out.read_text())
    sample = resp.json()["output_ids"][0]
    assert int(y) == sample, (y, sample)
    return dict(h=h, a=a, b=b, ph=ph, pa=pa, pb=pb, winner=sample)


def plan():
    # Interleave aligned cases with controls to detect reader or cache errors early.
    for i, r in enumerate(TASKS):
        f, flip, order, role, cue, shape, where = r["meta"]
        save = shape == "000" and cue in (
            "prefix",
            "suffix",
            "full",
            "first",
            "second",
            "recursive",
            "none",
            "both",
            "starts",
            "ends",
            "selfcall",
            "same",
        )
        save |= shape != "000" and f < 2
        yield dict(
            id=i,
            **dict(zip(("family", "flip", "order", "role", "cue", "shape", "where"), r["meta"])),
            **dict(zip(("helper", "first", "second"), r["names"])),
            n=len(r["ids"]),
            save=int(save),
            **trial(i, "save" if save else "plain"),
        )


def stream(name, rows):
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1"
    with open(name, "w", newline="") as fp:
        count = 0
        for n, row in enumerate(rows):
            if n == 0:
                w = csv.DictWriter(fp, fieldnames=row.keys())
                w.writeheader()
            w.writerow(row)
            count += 1
            if n % 64 == 0:
                fp.flush()
                print(name, n, row, flush=True)
        print("done", name, count, flush=True)


QSA = list(range(3, 40, 4))


def sample(f):
    return [(f, flip, flip ^ (f % 2), role) for flip in range(2) for role in range(2)]


def swap(i, j, tag, mode, layers, span=(-1, 0), heads=None):
    return dict(
        id=i,
        donor=j,
        group=tag,
        mode=mode,
        lo=layers[0],
        hi=layers[-1],
        start=span[0],
        end=span[1],
        heads=" ".join(map(str, heads or [])),
        **trial(i, mode, j, layers, span, heads),
    )


def calibrate():
    for f in [0, 1]:
        for m in sample(f)[:2]:
            i, j = idx(*m, "first"), idx(*m, "full")
            all_layers = list(range(40))
            trial(i, "save")
            trial(j, "save")
            yield swap(i, i, "noop", "att", all_layers)
            yield swap(i, j, "all", "att", all_layers)
            yield swap(i, i, "noop", "qgate", QSA)
            yield swap(i, j, "all", "qgate", QSA)
            yield swap(i, j, "all", "q", QSA)
            yield swap(i, j, "all", "gate", QSA)
            yield swap(i, j, "two", "att", all_layers, (-2, 0))
            yield swap(i, j, "if", "att", all_layers, (-2, -1))


if __name__ == "__main__":
    if sys.argv[1] == "base":
        stream("role-base.csv", plan())
    if sys.argv[1] == "calibrate":
        stream("role-calibration.csv", calibrate())
