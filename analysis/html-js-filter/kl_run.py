"""Serial client and checks for a paired last-layer KL scan on disposable storage."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

URL = "http://127.0.0.1:18243"
CFG = Path("pair.json")
ACTIVE = Path("active.bin")
OUT = Path("klout")


def run(job, mode="pair", validate=False):
    i, lo, first, hi = (job[k] for k in ["i", "start", "first", "stop"])
    ids = np.load(f"kl/{i}.npy", mmap_mode="r")[lo:hi]
    cfg = dict(i=i, start=lo, skip=first - lo, scale=0 if mode == "null" else 9, validate=validate)
    if mode in ("base", "edit"):
        cfg["single"] = 9 if mode == "edit" else 0
    CFG.write_text(json.dumps(cfg))
    ACTIVE.write_bytes(b"")
    try:
        payload = dict(input_ids=ids.tolist(), sampling_params=dict(temperature=0, max_new_tokens=1))
        if validate:
            payload.update(return_logprob=True, top_logprobs_num=8, logprob_start_len=len(ids) - 1)
        resp = requests.post(URL + "/generate", json=payload, timeout=700)
        if not resp.ok:
            raise RuntimeError((resp.status_code, resp.text[:500]))
        ans = resp.json()
        meta = ans["meta_info"]
        assert meta["prompt_tokens"] == len(ids) and not meta.get("cached_tokens")
        data = np.fromfile(ACTIVE, dtype=np.float32).reshape(-1, 16)
        if "single" not in cfg:
            assert len(data) == hi - first, (len(data), hi - first)
            assert np.isfinite(data[:-1]).all() and np.isfinite(data[-1, [0, 1, *range(4, 15)]]).all()
            assert data[:, :2].min() > -1e-5 and np.all(data[:, 6:10] < 1e-5)
            assert np.all(data[:, 6] >= data[:, 8]) and np.all(data[:, 7] >= data[:, 9])
            if not validate and int(data[-1, 4]) != ans["output_ids"][0]:
                print(
                    "Last position argmax differs",
                    job,
                    int(data[-1, 4]),
                    ans["output_ids"][0],
                    flush=True,
                )
        return data, meta["output_top_logprobs"][0] if validate else ans["output_ids"][0]
    finally:
        CFG.unlink(missing_ok=True)


def verify():
    case = dict(i=23, start=0, first=0, stop=27761)
    checks = {}
    for mode in ["null", "pair", "base", "edit", "base"]:
        data, top = run(case, mode, True)
        print(mode, "greedy", top[0][:2], flush=True)
        result = {"top": top}
        if len(data):
            result.update(
                pos=data[-1].tolist(),
                mean=float(data[:, 0].mean()),
                max=float(data[:, 0].max()),
                changes=int((data[:, 4] != data[:, 5]).sum()),
                flags=int((data[:, :2].max(1) >= 0.1).sum()),
            )
            print(
                result["pos"],
                "mean",
                result["mean"],
                "max",
                result["max"],
                "changes",
                result["changes"],
                flush=True,
            )
        checks[mode if mode not in checks else "restore"] = result
        (OUT / "verify.json").write_text(json.dumps(checks))
    assert checks["null"]["max"] < 1e-6
    for mode in ("null", "pair"):
        row = checks[mode]["pos"]
        assert abs(row[6] - checks[mode]["top"][0][0]) < 1e-4
    assert checks["pair"]["pos"][4:6] == [3423, 1050]
    assert [checks[m]["top"][0][1] for m in ["base", "edit", "restore"]] == [3423, 1050, 3423]


def scan():
    jobs = json.loads(Path("kl/jobs.json").read_bytes())
    for j, job in enumerate(jobs):
        dest = OUT / f"{j}.npy"
        if dest.exists():
            continue
        t = time.monotonic()
        a, top = run(job)
        seconds = time.monotonic() - t
        if j == 0:
            assert a[27760, 4] == 3423 and a[27760, 5] == 1050, a[27760].tolist()
            print("calibration", a[27760].tolist(), flush=True)
        m = a[:, :2].max(1)
        record = dict(
            window=j,
            **job,
            n=len(a),
            seconds=round(seconds, 2),
            mean=float(a[:, 0].mean()),
            max=float(m.max()),
            where=int(m.argmax() + job["first"]),
            top=int(top),
            flips=int((a[:, 4] != a[:, 5]).sum()),
            flags=int((m >= 0.1).sum()),
            severe=int((m >= 1).sum()),
            sha256=hashlib.sha256(a.tobytes()).hexdigest(),
        )
        with dest.with_suffix(".tmp").open("wb") as f:
            np.save(f, a)
        dest.with_suffix(".json").write_text(json.dumps(record))
        dest.with_suffix(".tmp").replace(dest)
        print(json.dumps(record), flush=True)
    Path("done").touch()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "verify":
        verify()
    elif sys.argv[1] == "scan":
        scan()
    elif sys.argv[1] == "both":
        verify()
        scan()
    else:
        raise ValueError(sys.argv[1])
