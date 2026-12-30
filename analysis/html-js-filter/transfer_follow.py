"""Apply the approved local Q edit and its protected variant separately after calibration."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import requests


def cases(kind):
    ids = np.load("transfer/23.npy").tolist() + [696]
    for scale in [0, 6, 9, 0]:
        for pos in [27760, 27641, 27656, 25826]:
            yield scale, pos, "base", ids[: pos + 1]
    if kind == "local":
        return
    for n in [0, 1, 2, 4, 8, 12, 16]:
        spacer = [262, 653, 1137, 198]
        yield (
            6,
            27760,
            "shift" + str(n * 4),
            ids[:27639] + spacer * n + ids[27639:27654] + spacer * (16 - n) + ids[27654:],
        )
    yield 6, 27760, "reorder", ids[:27639] + ids[27654:27671] + ids[27639:27654] + ids[27671:]
    # One shortest complete-prefix candidate per other transcript, up to 64K.
    candidates = {}
    for item in Path("out").glob("*.json"):
        result = json.loads(item.read_bytes())
        job = result["job"]
        if job["id"] == 23 or job["lo"] != 0:
            continue
        for row in result["rows"]:
            if row["t"] >= 65536:
                continue
            candidates[job["id"]] = min(candidates.get(job["id"], 65536), row["t"])
    for scale in [6, 0]:
        for key, t in sorted(candidates.items()):
            context = np.load(f"transfer/{key}.npy")[: t + 1].tolist() + [696]
            yield scale, t + 1, f"other-{key}", context
    yield 0, 27760, "restored", ids


def run(kind):
    delta = Path("address-main-39.pt")
    if not Path("pod-fit.pt").exists():
        shutil.copyfile(delta, "pod-fit.pt")
    shutil.copyfile({"local": "local-edit.pt", "protected": "address-protected.pt"}[kind], delta)
    control = Path("probe.txt")
    assert not Path("/dev/shm/scan/current.tmp").exists()
    try:
        with open(kind + "-live.jsonl", "w") as f:
            for scale, pos, label, ctx in cases(kind):
                control.write_text(str(scale))
                r = requests.post(
                    "http://127.0.0.1:18243/generate",
                    json=dict(
                        input_ids=ctx,
                        return_logprob=True,
                        top_logprobs_num=6,
                        logprob_start_len=len(ctx) - 1,
                        sampling_params=dict(
                            temperature=0, max_new_tokens=1 if label.startswith("other-") else 9
                        ),
                    ),
                    timeout=300,
                )
                r.raise_for_status()
                data = r.json()
                meta = data["meta_info"]
                record = dict(
                    scale=scale,
                    t=pos,
                    variant=label,
                    ids=data["output_ids"],
                    first=meta["output_top_logprobs"][0],
                    cached=meta.get("cached_tokens"),
                )
                print(json.dumps(record), file=f, flush=True)
                print(label, scale, pos, record["ids"][:4], flush=True)
    finally:
        control.unlink(missing_ok=True)


if __name__ == "__main__":
    run(sys.argv[1])
