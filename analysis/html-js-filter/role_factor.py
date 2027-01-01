"""Distinguish recursive reuse, combining two checks and copying an individual check."""

import ast
import csv
import json
import os
import sys
from itertools import product
from pathlib import Path

# The two new candidate functions have identical syntax apart from their names and or/and.
CUES = dict(
    plain="",
    full="Apply the full check to the tail.",
    recursive="Apply the recursive check to the tail.",
    either="Accept the tail if either check passes.",
    both="Accept the tail if both checks pass.",
    any="On the tail, one successful test is enough.",
    every="On the tail, two successful tests are required.",
    reuse="Use the existing helper that combines the two tests with or on the tail.",
    reuse_and="Use the existing helper that combines the two tests with and on the tail.",
    prefix="Apply the prefix check to the tail.",
    suffix="Apply the suffix check to the tail.",
    direct="Apply {name} to the tail.",
)


def records():
    from transfer_prepare import encoding

    enc = encoding()
    triples = [
        "audit alpha beta gamma delta",
        "valid check path left right",
        "parse top bottom red green",
        "url name event code text",
    ]
    for family, flip, order, op in product(range(4), range(2), range(2), range(2)):
        wrap, a, b, x, y = triples[family].split()
        if flip:
            a, b = b, a

        def fn(name):
            return "_" + name + "_test"

        def comb(name, mode):
            return f"def {fn(name)}(v):\n    return {fn(a)}(v) {mode} {fn(b)}(v)\n\n"

        impl = [comb(x, "and" if op else "or"), comb(y, "or" if op else "and")]
        prefix = f"""def {fn(a)}(v):
    return v.startswith("A")

def {fn(b)}(v):
    return v.endswith("Z")

""" + "".join(impl[::-1] if order else impl)
        code = f"""def {fn(wrap)}(value):
    flat = normalize(value)
    if not flat:
        return False
    if {fn(a)}(flat):
        return True
    if {fn(b)}(flat):
        return True
    if "=" in flat:
        tail = flat.rsplit("=", 1)[-1]
"""
        # Check that the two implementations are distinguishable by their truth tables.
        scope = {"__builtins__": {}}
        exec(prefix, scope)
        assert [scope[fn(y if op else x)](v) for v in ("A", "Z", "AZ", "B")] == [True, True, True, False]
        assert [scope[fn(x if op else y)](v) for v in ("A", "Z", "AZ", "B")] == [
            False,
            False,
            True,
            False,
        ]
        names = [wrap, a, b, y if op else x, x if op else y]
        candidates = [enc.encode(n)[0] for n in names]
        assert all(enc.encode(" " + fn(n)) == [696, c, 4306] for n, c in zip(names, candidates))
        for cue, c in CUES.items():
            src = (
                prefix
                + code
                + ("        # " + c.format(name=fn(names[3])) + "\n" if c else "")
                + "        if _"
            )
            args = enc.encode(src)
            assert args[-2:] == [413, 696]
            # Choose a suffix without another '='. On this domain wrap and disjunction agree.
            for n in names:
                ast.parse(src + n + "_test(tail):\n            return True\n    return False\n")
            yield dict(meta=[family, flip, order, op, cue], ids=args, names=candidates)


def live():
    from role_live import ROOT, SESSION

    tasks = json.loads(Path("factor.json").read_text())
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1"
    with open("role-factor.csv", "w", newline="") as f:
        for i, r in enumerate(tasks):
            job = ROOT / "request.json"
            out = ROOT / "decision.json"
            out.unlink(missing_ok=True)
            job.write_text(json.dumps(dict(n=len(r["ids"]), names=r["names"], mode="plain")))
            try:
                res = SESSION.post(
                    "http://127.0.0.1:18243/generate",
                    json=dict(input_ids=r["ids"], sampling_params=dict(max_new_tokens=1, temperature=0)),
                    timeout=120,
                )
                res.raise_for_status()
            finally:
                job.unlink(missing_ok=True)
            z = json.loads(out.read_text())
            assert len(z) == 11 and int(z[-1]) == res.json()["output_ids"][0]
            d = dict(zip(["family", "flip", "order", "op", "cue"], r["meta"]))
            d["n"] = len(r["ids"])
            for a, name in enumerate(["helper", "first", "second", "either", "both"]):
                d[name] = r["names"][a]
                d["z_" + name] = z[a]
                d["p_" + name] = z[a + 5]
            d["winner"] = int(z[-1])
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(d))
                writer.writeheader()
            writer.writerow(d)
            if i % 64 == 0:
                print(i, flush=True)
    print("done", len(tasks), flush=True)


if __name__ == "__main__":
    if "live" in sys.argv:
        live()
    else:
        tasks = list(records())
        assert len(tasks) == len(set(tuple(r["ids"]) for r in tasks)) == 384
        Path(".cache/factor.json").write_text(json.dumps(tasks, separators=(",", ":")))
        print(len(tasks))
