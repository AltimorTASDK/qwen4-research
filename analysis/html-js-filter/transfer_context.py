"""Separate operator identity, immediately preceding guard, and ordinal position."""

import json
from pathlib import Path

import numpy as np
import torch

import transfer_order as order
from transfer_prefill import RAM


def variants():
    ids = np.load("transfer/23.npy").tolist() + [696]
    guard = ids[27629:27639]
    first, second = ids[27639:27654], ids[27654:27671]
    assert guard[-2] == 3439 and first[-2] == 2912
    assert first[1] == second[1] == 413
    for rev in [False, True]:
        f, s = (second, first) if rev else (first, second)
        for label in ["elif1", "elif2", "elif_both", "guard1", "guard2", "guard_after", "move", "false"]:
            a, b = f.copy(), s.copy()
            before, between, end = guard, [], []
            if label in ("elif1", "elif_both"):
                a[1] = 4265
            if label in ("elif2", "elif_both"):
                b[1] = 4265
            if label == "guard1":
                before = guard + guard
            if label == "guard2":
                between = guard
            if label == "guard_after":
                end = guard
            if label == "move":
                before, between = [], guard
            if label == "false":
                a[-2] = 3439  # Deliberately changes semantics. Diagnostic control only.
            start = 27629 + len(before)
            ctx = ids[:27629] + before + a + between + b + end + ids[27671:]
            slots = [27612, start + 2, start + len(a) + len(between) + 2]
            assert [ctx[i] for i in slots] == [696] * 3
            yield rev, label, ctx, slots


if __name__ == "__main__":
    torch.set_default_device("cuda")
    import portable

    order.m = portable
    assert not Path("probe.txt").exists() and not (RAM / "current.tmp").exists()
    with open("context.jsonl", "w") as f:
        for rev, label, ids, slots in variants():
            rows = order.collect(ids, slots)
            print(json.dumps(dict(reverse=rev, label=label, rows=rows)), file=f, flush=True)
            print(rev, label, rows[0]["mass"], rows[0]["aux"], flush=True)
