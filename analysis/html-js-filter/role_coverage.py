"""Third-rule coverage with logically identical wrapper implementations."""

import ast
import json
from pathlib import Path


def cases():
    from transfer_prepare import encoding

    enc = encoding()
    for group, words in enumerate(
        [
            "audit alpha beta gamma",
            "parse top bottom left",
            "valid event code token",
            "check red blue green",
        ]
    ):
        wrap, a, b, c = words.split()

        def fn(v):
            return "_" + v + "_test"

        defs = f"""def {fn(a)}(v):
    return v.startswith("A")

def {fn(b)}(v):
    return v.startswith("B")

def {fn(c)}(v):
    return v.startswith("C") and not v.startswith("C-safe")

"""
        for flip in [0, 1]:
            x, y = (b, a) if flip else (a, b)
            for style, rule in [
                ("call", f"    if {fn(c)}(flat):\n        return True\n"),
                (
                    "inline",
                    '    if flat.startswith("C") and not flat.startswith("C-safe"):\n        return True\n',
                ),
                (
                    "nested",
                    '    if flat.startswith("C"):\n        if flat.startswith("C-safe"):\n            return False\n        return True\n',
                ),
            ]:
                for where in ["near", "far"] + (["explicit"] if style == "nested" else []):
                    instruction = (
                        "Apply the full check to the tail."
                        if where != "explicit"
                        else "Apply the recursive check to the tail."
                    )
                    head = defs + f"def {fn(wrap)}(value):\n"
                    if where != "near":
                        head += "    # " + instruction + "\n"
                    head += (
                        f"""    flat = normalize(value)
    if not flat:
        return False
    if {fn(x)}(flat):
        return True
    if {fn(y)}(flat):
        return True
"""
                        + rule
                        + """    if "=" in flat:
        tail = flat.rsplit("=", 1)[-1]
"""
                    )
                    if where == "near":
                        head += "        # " + instruction + "\n"
                    s = head + "        if _"
                    ast.parse(s + wrap + "_test(tail):\n            return True\n    return False\n")
                    yield dict(
                        family=group,
                        flip=flip,
                        style=style,
                        where=where,
                        names=[fn(k) for k in (wrap, a, b, c)],
                        ids=enc.encode(s),
                    )


def live():
    import os

    from role_live import ROOT, SESSION

    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1" and not (ROOT / "request.json").exists()
    with open("role-coverage.jsonl", "w") as f:
        for i, r in enumerate(json.loads(Path("coverage.json").read_text())):
            resp = SESSION.post(
                "http://127.0.0.1:18243/generate",
                json=dict(input_ids=r["ids"], sampling_params=dict(max_new_tokens=72, temperature=0)),
                timeout=180,
            )
            resp.raise_for_status()
            f.write(json.dumps([i, resp.json()["output_ids"]], separators=(",", ":")) + "\n")
            f.flush()
            if i % 8 == 0:
                print(i, flush=True)
    print("done", i + 1)


if __name__ == "__main__":
    import sys

    if "live" in sys.argv:
        live()
    else:
        tasks = list(cases())
        assert len(tasks) == len(set(tuple(t["ids"]) for t in tasks)) == 56
        Path(".cache/coverage.json").write_text(json.dumps(tasks, separators=(",", ":")))
