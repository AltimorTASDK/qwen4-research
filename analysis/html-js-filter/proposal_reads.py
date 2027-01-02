"""Observe the redistribution of last-layer attention across repeated identifiers."""

import json
from pathlib import Path

import torch

import proposal_live as live


def reads():
    torch.set_num_threads(2)
    live.TASKS = json.loads(Path("url.json").read_bytes())
    for i, t in enumerate(live.TASKS):
        if t["panel"] != "same" or t["variant"] not in ("narrow", "generic", "other"):
            continue
        ids = t["ids"]
        a, b = t["ends"]["intro"], t["ends"]["A"]
        ix = [k for k, v in enumerate(ids[:-1]) if v == 696]
        assert [ids[k + 1] for k in ix] == t["names"][:2] + t["names"][1:2] + t["names"][:2] + t[
            "names"
        ][1:2]
        edges = ["old_def", "old_first", "old_second", "def", "first", "second"]
        live.trial(i, save=0, snap="read")
        data = torch.load("read.pt", map_location="cpu", weights_only=True)["edges"]
        for ly in (27, 31, 35, 39):
            for h, x in enumerate(data[ly // 4, 1]):
                visits = dict(zip(edges, x[[k + 1 for k in ix]].tolist()))
                visits.update(zip(["underscore_" + role for role in edges], x[ix].tolist()))
                yield dict(
                    i=i,
                    f=t["f"],
                    variant=t["variant"],
                    layer=ly,
                    head=h,
                    **visits,
                    A=float(x[a:b].sum()),
                    noun=float(x[b - 2]),
                    before=float(x[-4:-1].sum()),
                    self_mass=float(x[-1]),
                    max_row=int(x.argmax()),
                    max_mass=float(x.max()),
                )


if __name__ == "__main__":
    live.stream("reads", reads())
