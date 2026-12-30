"""Prepare reversible token IDs only. Keep names, byte offsets and roles on the local machine."""

import csv
import hashlib
import json

import numpy as np

from transfer_prepare import BASE, HERE, encoding

STAGE = HERE / ".cache" / "kl"
LIMIT = 196352
HISTORY = 32768


def jobs(i, n):
    first = 0
    while first < n:
        start = max(0, first - HISTORY)
        stop = min(n, start + LIMIT)
        yield dict(i=i, start=start, first=first, stop=stop)
        first = stop


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    (STAGE.parent / ".gitignore").write_text("*\n")
    enc = encoding()
    inv = list(csv.DictReader((HERE / "transfer-inventory.csv").open(encoding="utf8")))
    files = sorted(BASE.rglob("trajectory.txt"))
    assert len(files) == len(inv)
    work = []
    for i, path in enumerate(files):
        source = path.read_bytes()
        ref = inv[i]
        assert str(i) == ref["id"] and path.parent.relative_to(BASE).as_posix() == ref["task"]
        assert hashlib.sha256(source).hexdigest() == ref["digest"]
        ids = enc.encode(source.decode("utf8"), allowed_special="all")
        assert len(ids) == int(ref["tokens"]) and enc.decode_bytes(ids) == source
        if i == 23:
            assert ids[27759:27762] == [413, 696, 3423]
        np.save(STAGE / f"{i}.npy", np.asarray(ids, dtype=np.int32))
        work.extend(jobs(i, len(ids)))
    work.sort(key=lambda x: (x["i"] != 23, x["first"] > 0, x["i"], x["first"]))
    assert sum(j["stop"] - j["first"] for j in work) == sum(int(r["tokens"]) for r in inv)
    (STAGE / "jobs.json").write_text(json.dumps(work))
    print(
        len(files),
        len(work),
        sum(j["stop"] - j["first"] for j in work),
        sum(j["stop"] - j["start"] for j in work),
    )


if __name__ == "__main__":
    main()
