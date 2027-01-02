"""Paired next-token and causal tests on teacher-forced synthetic prefixes."""

import csv
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path("/root/scan")
TASKS = json.loads((ROOT / "proposals.json").read_bytes())
INDEX = {(r["panel"], r["f"], r["variant"]): i for i, r in enumerate(TASKS)}
SESSION = requests.Session()
QSA = list(range(3, 40, 4))
ALL = list(range(40))
GDN = [i for i in ALL if i not in QSA]


def trial(i, **kwargs):
    assert os.environ["SCAN_DISPOSABLE_POD"] == "1"
    r = TASKS[i]
    job = ROOT / "proposal.json"
    out = ROOT / "scores.json"
    out.unlink(missing_ok=True)
    cfg = dict(n=len(r["ids"]), q=r["ends"]["target"] - 1, names=r["names"], **kwargs)
    job.write_text(json.dumps(cfg))
    try:
        result = SESSION.post(
            "http://127.0.0.1:18243/generate",
            json=dict(input_ids=r["ids"], sampling_params=dict(max_new_tokens=1, temperature=0)),
            timeout=180,
        )
        result.raise_for_status()
    finally:
        job.unlink(missing_ok=True)
    scores = json.loads(out.read_text())
    assert scores["next_end"] == result.json()["output_ids"][0], scores
    return scores


def stream(name, rows):
    with open("proposal-" + name + ".csv", "w", newline="") as fp:
        for i, row in enumerate(rows):
            if i == 0:
                w = csv.DictWriter(fp, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            if i % 48 == 0:
                fp.flush()
                print(name, i, flush=True)
    print("done", name, i + 1, flush=True)


def base():
    for i, t in enumerate(TASKS):
        yield dict(i=i, panel=t["panel"], f=t["f"], variant=t["variant"], n=len(t["ids"]), **trial(i))


def pair(panel, f, contrast="narrow", control="generic"):
    a = INDEX[panel, f, contrast]
    b = INDEX[panel, f, control]
    e = TASKS[a]["ends"]
    assert e == TASKS[b]["ends"]
    q = e["target"] - 1
    spans = dict(
        A=[e["intro"], e["A"]],
        B=[e["A"], e["B"]],
        C=[e["B"], e["C"]],
        BC=[e["A"], e["C"]],
        intro=[0, e["intro"]],
        defs=[e["C"], e["defs"]],
        header=[e["defs"], e["header"]],
        calls=[e["header"], e["second"]],
        first=[e["header"], e["first"]],
        second=[e["first"], e["second"]],
        rule=[e["second"], e["rule"]],
        body=[e["C"], e["rule"]],
        split=[e["rule"], q - 3],
        pre=[q - 3, q],
        tail=[e["rule"], q],
        if_token=[q - 1, q],
        indent=[q - 3, q - 1],
        under=[q, q + 1],
        guard=[q + 1, e["guard"] - 1],
        last=[e["guard"] - 1, e["guard"]],
        before=[0, q],
        decision=[q - 3, q + 1],
        prefix=[0, e["guard"] - 1],
    )
    assert TASKS[a]["ids"][e["A"] :] == TASKS[b]["ids"][e["A"] :]
    return (a, b), spans


def prepare(ids):
    return [trial(i, save=j) for j, i in enumerate(ids)]


def test(ids, spans, run, side=0, layers=ALL, clamp=None, source=None, mode="input", heads=None, **kw):
    # side=0 is narrow recipient. Side 1 is generic recipient.
    def bounds(key):
        return spans[key] if isinstance(key, str) else key

    def label(x):
        return x if isinstance(x, str) else "-".join(map(str, x)) if x is not None else ""

    arg = dict(
        side=side,
        layers=layers,
        clamp=bounds(clamp),
        source=bounds(source),
        mode=mode,
        heads=heads,
        **kw,
    )
    return dict(
        i=ids[side],
        donor=ids[1 - side],
        run=run,
        side=side,
        clamp=label(clamp),
        source=label(source),
        mode=mode,
        lo=layers[0],
        hi=layers[-1],
        count=len(layers),
        heads=label(heads),
        **trial(ids[side], **arg),
    )


def screen(fs=range(8), panel="short"):
    for f in fs:
        ids, s = pair(panel, f)
        prepare(ids)
        for j in [0, 1]:
            for src in [
                "before",
                "A",
                "BC",
                "B",
                "C",
                "body",
                "defs",
                "header",
                "calls",
                "rule",
                "tail",
                "split",
                "pre",
                "if_token",
                "indent",
            ]:
                yield test(ids, s, "direct", j, clamp="before", source=src)
            for src in [
                "A",
                "BC",
                "body",
                "tail",
                "pre",
                "if_token",
                "indent",
                "under",
                "decision",
                "before",
                "guard",
                "prefix",
                "last",
            ]:
                yield test(ids, s, "output", j, source=src, mode="output")
            for src in ["A", "BC", "body", "tail", "pre", "if_token", "under", "guard"]:
                yield test(ids, s, "propagate", j, source=src)
                yield test(ids, s, "block", j, clamp=src, source="A", block=True)
            for kind, ls in [("qsa", QSA), ("gdn", GDN)]:
                for src in ["before", "A", "BC", "body", "tail"]:
                    yield test(ids, s, kind, j, ls, "before", src)
            for mode in ["query", "gate", "qgate"]:
                yield test(ids, s, "target", j, QSA, source="under", mode=mode)
            for src in ["A", "BC", "body", "tail", "decision", "guard", "prefix"]:
                yield test(ids, s, "end", j, clamp="prefix", source=src)


def check():
    ids, s = pair("short", 0)
    print(ids, s, flush=True)
    print(prepare(ids), flush=True)
    for x in [
        test(ids, s, "zero", clamp="before"),
        test(ids, s, "input", source="A"),
        test(ids, s, "output", source="under", mode="output"),
        test(ids, s, "pre", source="before", clamp="before"),
        test(ids, s, "query", source="under", mode="query", layers=QSA),
    ]:
        print(x, flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "check":
        check()
    else:
        stream(name, dict(base=base, screen=screen)[name]())
