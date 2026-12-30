"""Collect the pinned replay's BF16 attention, mixing and vocabulary projections."""
from pathlib import Path
import json
import re
from concurrent.futures import ThreadPoolExecutor
import time

import requests
import torch

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
CACHE.mkdir(exist_ok=True)
(CACHE / ".gitignore").write_text("*\n")
REV = "00b1f612ea8c24739c2fc38d010d92ce54349e22"
BASE = f"https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/resolve/{REV}/"
QSA = list(range(3, 40, 4))
DELTA = [14, 17, 18, 21, 22, 24, 25, 26, 28, 32, 33, 34, 36, 37, 38]


def fetch(n, a, b):
    for attempt in range(4):
        try:
            url = BASE + f"model-{n:05d}-of-00004.safetensors"
            r = requests.get(url, headers={"Range": f"bytes={a}-{b-1}"}, timeout=90)
            r.raise_for_status()
            assert r.status_code == 206 and r.headers["Content-Range"].startswith(f"bytes {a}-{b-1}/")
            assert len(r.content) == b - a
            return r.content
        except (AssertionError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def initialize(layers=None, include_head=True, routers=()):
    layers = QSA + DELTA if layers is None else layers
    groups = []
    index = {}
    for n in [2, 3, 4]:
        header = CACHE / f"header{n}.json"
        if not header.exists():
            blob = fetch(n, 0, 12_000_001)
            header.write_bytes(blob[8:8+int.from_bytes(blob[:8], "little")])
        size = header.stat().st_size + 8
        ranges = []
        for key, m in json.loads(header.read_bytes()).items():
            if key != "lm_head.weight" and not key.startswith("model.language_model."):
                continue
            layer = re.search(r"layers\.(\d+)\.", key)
            if not (include_head and key == "lm_head.weight") and ".hyper_connection_mixer." not in key and not (
                layer and int(layer[1]) in layers and
                (".self_attn." in key or ".linear_attn." in key or "_hyper_connection." in key or
                 (int(layer[1]) in routers and ".mlp." in key and ".experts." not in key))
            ):
                continue
            assert m["dtype"] == "BF16"
            a, b = m["data_offsets"]
            ranges.append((a + size, b + size, key, m["shape"]))
        for a, b, key, shape in sorted(ranges):
            if groups and groups[-1][0] == n and a - groups[-1][2] <= 65536 and b-groups[-1][1]<100_000_000:
                groups[-1][2] = b
            else:
                groups.append([n, a, b])
            base = groups[-1][1]
            index[key] = [f"{n}-{base}.bf16", a-base, shape]
    (CACHE / "index.json").write_text(json.dumps(index))
    def collect(group):
        n, a, b = group
        dest = CACHE / f"{n}-{a}.bf16"
        if dest.is_file() and dest.stat().st_size == b-a:
            return
        temp = dest.with_suffix(".part")
        with temp.open("wb") as fp:
            for start in range(a, b, 50_000_000):
                fp.write(fetch(n, start, min(b, start+50_000_000)))
        temp.replace(dest)
        print("saved", dest.name, dest.stat().st_size, flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(collect, sorted(groups, key=lambda g:g[1]-g[2])))


def weight(key):
    name, offset, shape = json.loads((CACHE / "index.json").read_bytes())[key]
    path = CACHE / name
    storage = torch.from_file(str(path), size=path.stat().st_size//2, dtype=torch.bfloat16)
    return storage.narrow(0, offset//2, torch.Size(shape).numel()).view(shape)


if __name__ == "__main__":
    initialize()
