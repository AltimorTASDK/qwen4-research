"""R readouts on the stored Qwen4 trace, using the interpbench replay reader."""
from pathlib import Path
import bisect
import csv
import json
import os
import sys

import torch
from weights import ROOT, CACHE, weight

sys.path.insert(0, os.getenv("INTERPBENCH", str(ROOT.parents[2] / "interpbench")))
from backend.saved import SavedTrace
from backend.saved_lenses import ModelFiles
from huggingface_hub.constants import HF_HUB_CACHE

torch.set_num_threads(6)
sys.stdout.reconfigure(encoding="utf-8")
TRACE = SavedTrace(ROOT.parents[1] / "transcripts/base/terminal-bench-4.1/html-js-filter")
assert TRACE.sha == "191a589250b2ec4956bbc0ed9bd55ee1d6c7853ce896511b1880b9e497f9fe8c"
LENS = (Path(HF_HUB_CACHE) / "models--lyraaaa--qwen4-rs-lenses/snapshots" /
        "0f135a32ebef0648c67e27a196bbfc778ae971ee/qwen4-35b-a3b/r-lens")
VOC = ModelFiles("Qwen/Qwen4-35B-A3B")
WORDS = VOC.vocabulary()
START, CONTAINS = 25322, 8521
TARGETS = [24287, 27673]
assert all(TRACE.ids[t:t+2] == [9766, START] for t in TARGETS)
assert [WORDS[i] for i in (START, CONTAINS)] == [".startswith", ".contains"]
LINE_BYTES = [0]
for ln in TRACE.text.splitlines(keepends=True):
    LINE_BYTES.append(LINE_BYTES[-1]+len(ln))


def lineno(i):
    return bisect.bisect_right(LINE_BYTES, TRACE.offsets[i])


def line(n):
    return tuple(bisect.bisect_left(TRACE.offsets, x) for x in LINE_BYTES[n-1:n+1])


def text(a, b):
    return TRACE.text[TRACE.offsets[a]:TRACE.offsets[b]].decode(errors="replace")


def maps(mid=False):
    data = torch.load(LENS / ("mid.pt" if mid else "lens.pt"), mmap=True, weights_only=True, map_location="cpu")
    return {int(i): m for i, m in data["J"].items()}


def rows(site, ts):
    return torch.cat([TRACE.read_site(site, i, i+1)[0] for i in ts]).float()


def save(name, records):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def readouts():
    R = maps()
    head = weight("lm_head.weight")
    ref = VOC.tensor("lm_head.weight")
    print("Qwen and NVIDIA output heads identical:", torch.equal(head, ref))
    h = torch.stack([rows(f"model.layers.{l}.output", TARGETS) for l in range(40)])
    z = torch.stack([h[l] @ R[l].T for l in range(39)])  # [layer,position,branch,width]
    final = rows("model.final_norm.output", TARGETS)
    vectors = torch.cat([z.flatten(0, 2), final])
    scores = torch.cat([vectors @ part.float().T for part in head.split(8192)], dim=1)
    records = []
    for ix, logits in enumerate(scores):
        l, rem = divmod(ix, 8)
        pos, branch = divmod(rem, 4) if l < 39 else (rem, "final")
        row = dict(line=lineno(TARGETS[pos]), token=TARGETS[pos], stream=branch, layer=l if l < 39 else "head")
        for v in [START, CONTAINS, 2571, 38783, 303, 5121, 17534, 10749, 9012]:
            label = WORDS[v].strip()
            row[label] = round(logits[v].item(), 6)
            row[label+"_rank"] = int((logits > logits[v]).sum())+1
        row["gap"] = round((logits[START] - logits[CONTAINS]).item(), 6)
        top = logits.topk(8)
        row["top8"] = json.dumps([WORDS[j] for j in top.indices], ensure_ascii=False)
        records.append(row)
        if l == 39:
            probs = logits.softmax(0)
            print(row["line"], [(WORDS[i], float(logits[i]), int((logits>logits[i]).sum())+1, float(probs[i])) for i in top.indices.tolist()+[CONTAINS]])
    save("lens.csv", records)
    torch.save(dict(h=h, z=z, final=final), CACHE / "resid.pt")


if __name__ == "__main__":
    readouts()
