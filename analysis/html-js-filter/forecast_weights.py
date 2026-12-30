"""Cache just the BF16 draft module and shared token embeddings from the pinned checkpoint."""

import json
from concurrent.futures import ThreadPoolExecutor

import torch

from weights import CACHE, QSA, fetch, initialize


def prepare():
    initialize(QSA, include_head=False)
    jobs = []
    entries = {}
    for n in [2, 4]:
        header = CACHE / f"header{n}.json"
        base = header.stat().st_size + 8
        meta = json.loads(header.read_bytes())
        for key, m in meta.items():
            if key != "model.language_model.embed_tokens.weight" and not key.startswith("mtp."):
                continue
            assert m["dtype"] == "BF16"
            a, b = m["data_offsets"]
            entries[key] = [n, a, b, m["shape"]]
        lo = min(a for i, a, b, shape in entries.values() if i == n)
        hi = max(b for i, a, b, shape in entries.values() if i == n)
        for k, v in entries.items():
            if v[0] == n:
                v[1] -= lo
                v[2] -= lo
        dest = CACHE / f"forecast-{n}.bf16"
        if dest.is_file() and dest.stat().st_size == hi - lo:
            continue
        path = dest.with_suffix(".part")
        with path.open("wb") as f:
            f.truncate(hi - lo)
        for start in range(lo, hi, 32_000_000):
            jobs.append((path, n, start - lo, base + start, base + min(hi, start + 32_000_000)))

    def collect(job):
        path, n, offset, a, b = job
        chunk = fetch(n, a, b)
        with path.open("r+b") as f:
            f.seek(offset)
            f.write(chunk)

    with ThreadPoolExecutor(5) as pool:
        for j, _ in enumerate(pool.map(collect, jobs)):
            if j % 10 == 0:
                print(j + 1, "of", len(jobs), flush=True)
    for path in {j[0] for j in jobs}:
        path.replace(path.with_suffix(".bf16"))
    (CACHE / "forecast.json").write_text(json.dumps(entries))


def tensor(key):
    n, a, b, shape = json.loads((CACHE / "forecast.json").read_text())[key]
    path = CACHE / f"forecast-{n}.bf16"
    values = torch.from_file(str(path), size=path.stat().st_size // 2, dtype=torch.bfloat16)
    return values[a // 2 : b // 2].view(shape)


if __name__ == "__main__":
    prepare()
