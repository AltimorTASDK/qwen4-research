"""Read only generated token IDs. No generated code runs on the pod."""

import json
import os
from pathlib import Path

from role_live import ROOT, SESSION, TASKS


def run():
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1" and not (ROOT / "request.json").exists()
    factor = json.loads(Path("factor.json").read_text())
    jobs = []
    for i, t in enumerate(TASKS):
        f, flip, order, role, cue, shape, where = t["meta"]
        if f >= 4 or where != "near" or shape != "000":
            continue
        if cue in ("both", "full", "none", "composite", "recursive") or (
            cue in ("prefix", "suffix", "second") and flip == order
        ):
            jobs.append(("base", i, t))
    for i, t in enumerate(factor):
        f, flip, order, role, cue = t["meta"]
        if cue in ("both", "either", "full") or (cue in ("reuse", "reuse_and") and flip == order):
            jobs.append(("factor", i, t))
    with open("role-samples.jsonl", "w") as fp:
        for k, (source, i, r) in enumerate(jobs):
            res = SESSION.post(
                "http://127.0.0.1:18243/generate",
                json=dict(input_ids=r["ids"], sampling_params=dict(temperature=0, max_new_tokens=40)),
                timeout=180,
            )
            res.raise_for_status()
            ids = res.json()["output_ids"]
            fp.write(json.dumps([source, i, ids], separators=(",", ":")) + "\n")
            fp.flush()
            if k % 16 == 0:
                print(k, len(jobs), len(ids), flush=True)
    print("done", len(jobs), flush=True)


if __name__ == "__main__":
    run()
