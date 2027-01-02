"""Control the direct and indirect paths for a change in A's seven-token predicate."""

import json
import sys
from pathlib import Path

import proposal_live as live


def paths(panel="short", fs=range(4), control="plain"):
    for f in fs:
        ids, s = live.pair(panel, f, "narrow", control)
        live.prepare(ids)
        q = s["under"][0]
        cut = [0, q - 3]
        for j in (0, 1):
            for ly in live.QSA:
                for src in ["A", "BC", "body", "split", cut]:
                    # Restore the target read at the perturbed layer so this can only get
                    # to the name via newline, indent or if at a later layer.
                    yield live.test(
                        ids, s, "via_pre", j, [ly], cut, src, restore=[[[ly], q, q + 1, [], j]]
                    )
                yield live.test(ids, s, "direct", j, [ly], "before", "A")
            for ly in live.GDN:
                yield live.test(ids, s, "gdn_pre", j, [ly], "before", "pre")
            for ly in range(0, 40, 4):
                yield live.test(ids, s, "block_pre", j, list(range(ly, ly + 4)), "before", "pre")
            for src in ["A", "BC", "body", "split", "pre", "before"]:
                yield live.test(ids, s, "direct", j, live.ALL, "before", src)


def truncate(tasks):
    for r in tasks:
        r["ids"] = r["ids"][: r["ends"]["target"]]


def cross_setup():
    live.TASKS = json.loads(Path("cross.json").read_bytes())
    truncate(live.TASKS)
    return {(r["f"], r["swapped"], r["reverse"], r["variant"]): i for i, r in enumerate(live.TASKS)}


def cross_pair(index, f, sw, rv, op="starts"):
    ids = tuple(index[f, sw, rv, op + "_" + v] for v in ["match", "search"])
    a, b = [live.TASKS[i] for i in ids]
    diff = [t for t, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y]
    lo, hi, q = [a["ends"][k] for k in ("intro", "A", "target")]
    q -= 1
    assert diff == [hi - 2] and len(a["ids"]) == len(b["ids"])
    # Last two occurrences are the name tokens on calls with flat as argument.
    pos = [i for i in range(hi, q) if a["ids"][i] in a["names"][6:8] and a["ids"][i - 1] == 696]
    assert len(pos) == 2, pos
    pos = [a["ids"].index(464, hi) + 1, None, *pos]
    rule = a["ids"].index(9766, pos[3]) - 2
    s = dict(
        noun=[hi - 2, hi - 1],
        A=[lo, hi],
        BClater=[hi, pos[0] - 1],
        definitions=[pos[0] - 1, pos[2] - 2],
        first=[pos[2] - 2, pos[3] - 2],
        second=[pos[3] - 2, rule],
        calls=[pos[2] - 2, rule],
        later=[rule, q - 3],
        pre=[q - 3, q],
        under=[q, q + 1],
        before=[0, q],
    )
    return ids, s


def cross():
    index = cross_setup()
    for f in range(8):
        for rv in (0, 1):
            ids, s = cross_pair(index, f, f % 2, rv)
            live.prepare(ids)
            for j in (0, 1):
                for src in [
                    "noun",
                    "A",
                    "BClater",
                    "definitions",
                    "calls",
                    "first",
                    "second",
                    "later",
                    "pre",
                    "before",
                ]:
                    yield live.test(ids, s, "source", j, live.ALL, "before", src)
                for mode in ["query", "gate", "qgate"]:
                    yield live.test(ids, s, "projection", j, live.QSA, source="under", mode=mode)
                for label, layers in [("sparse", live.QSA), ("recurrent", live.GDN)]:
                    for src in ["A", "pre", "calls", "before"]:
                        yield live.test(ids, s, label, j, layers, "before", src)
                for src in ["A", "pre", "calls"]:
                    yield live.test(ids, s, "send", j, source=src)
                for src in ["noun", "calls"]:
                    for mode in ["k", "v"]:
                        yield live.test(ids, s, "kind", j, live.QSA, "before", src, mode=mode)
                for ly in live.QSA:
                    yield live.test(ids, s, "noun_read", j, [ly], "before", "noun")
                    yield live.test(ids, s, "target", j, [ly], source="under", mode="output")


if __name__ == "__main__":
    name = sys.argv[1]
    truncate(live.TASKS)
    if name == "lexroutes":
        live.stream(name, cross())
    elif name == "fine":
        import proposal_anchor

        proposal_anchor.setup()
        truncate(live.TASKS)
        live.stream(name, paths("aligned", range(4), "generic"))
    elif name == "mediation":
        live.stream(name, paths())
