"""Build a token-only workload. A missing definition or repeat rules out a trigger."""

import ast
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import tiktoken
from huggingface_hub.constants import HF_HUB_CACHE
from tiktoken.load import load_tiktoken_bpe

HERE = Path(__file__).resolve().parent
OUT = HERE / ".cache" / "transfer"
BASE = HERE.parents[1] / "transcripts/base/terminal-bench-4.1"
CFG = (
    Path(HF_HUB_CACHE) / "models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8"
)
OPS = {413, 4265, 466, 460, 524, 321}


def encoding():
    tree = ast.parse((CFG / "tokenization_qwen4.py").read_text("utf8"))
    pattern = next(
        ast.literal_eval(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "pat_str"
    )
    d = json.loads((CFG / "tokenizer_config.json").read_bytes())["added_tokens_decoder"]
    special = {
        d.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i for i in range(248044, 248320)
    }
    return tiktoken.Encoding(
        name="qwen4",
        pat_str=pattern,
        mergeable_ranks=load_tiktoken_bpe(str(CFG / "tiktoken.model")),
        special_tokens=special,
    )


def main():
    enc = encoding()
    OUT.mkdir(exist_ok=True, parents=True)
    vocab = [enc.decode([i]) for i in range(248320)]
    (OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), "utf8")
    records = []
    sizes = np.array([len(enc.decode_single_token_bytes(j)) for j in range(248320)])
    for i, path in enumerate(sorted(BASE.rglob("trajectory.txt"))):
        raw = path.read_bytes()
        key = path.parent.relative_to(BASE).as_posix()
        ids = enc.encode(raw.decode("utf8"), allowed_special="all")
        assert enc.decode_bytes(ids) == raw
        if key == "html-js-filter":
            from readouts import TRACE

            print(len(ids), len(TRACE.ids), flush=True)
            assert ids == TRACE.ids
        # A name must have been declared somewhere in the prefix.
        defs = [
            (m.end(), m[1].decode()) for m in re.finditer(rb"\bdef +(_[A-Za-z][A-Za-z_0-9]*)\s*\(", raw)
        ]
        seen = set()
        ops = []
        eligible = []
        assistant = False
        ends = sizes[ids].cumsum()
        for j, x in enumerate(ids):
            if x == 248045:
                assistant = ids[j + 1 : j + 2] == [74455]
            elif x == 248046:
                assistant = False
            if j > 1 and ids[j - 2] in OPS and ids[j - 1] == 696 and vocab[x].isidentifier():
                seen.add(ids[j - 2])
            if assistant and x in OPS:
                ops.append(j)
                if x in seen and defs and defs[0][0] <= ends[j]:
                    eligible.append(j)
        linebreaks = np.flatnonzero(np.frombuffer(raw, dtype=np.uint8) == 10)
        names = [(int(np.searchsorted(ends, n)), name) for n, name in defs]
        lines = (np.searchsorted(linebreaks, ends[ops] - 1) + 1).tolist()
        n = eligible[-1] + 1 if eligible else 0
        if key == "html-js-filter":
            assert 27759 in eligible
            n = 27760
        r = dict(
            id=i,
            task=key,
            tokens=len(ids),
            operators=len(ops),
            eligible=len(eligible),
            prefill=n,
            digest=hashlib.sha256(raw).hexdigest(),
        )
        print(i, key, len(ids), len(ops), len(eligible), n, flush=True)
        records.append(r)
        if n:
            np.save(OUT / f"{i}.npy", np.asarray(ids[:n], dtype=np.int32))
            (OUT / f"{i}.json").write_text(
                json.dumps(dict(**r, defs=names, ops=ops, lines=lines, sites=eligible))
            )
    with (HERE / "transfer-inventory.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(sum(r["prefill"] for r in records))


if __name__ == "__main__":
    main()
