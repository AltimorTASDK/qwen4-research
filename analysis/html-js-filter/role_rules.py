"""Synthetic anchored versus unanchored search. Let the model choose any guard after if."""

import ast
import json
from pathlib import Path


def cases():
    from transfer_prepare import encoding

    enc = encoding()
    for family, words in enumerate(["audit TAG", "label CODE", "parse ITEM", "check KEY"]):
        fn, p = words.split()
        wrap, a, b = "_" + fn + "_test", "_" + p + "_RE", "_" + p + "_ALT_RE"
        full = "Apply the full check to the tail."
        for anchored in [0, 1]:
            for cue in ("none", "near", "far", "revision", "earlier", "recursive"):
                head = f"""import re

{a} = re.compile("A")
{b} = re.compile("{"^" if anchored else ""}B")

def {wrap}(value):
"""
                if cue in ("far", "revision", "earlier", "recursive"):
                    if cue == "revision":
                        head += "    # First idea: apply only the first pattern to the tail. Revised plan follows.\n"
                    if cue == "earlier":
                        head += (
                            "    # First idea: apply both patterns to the tail. Revised plan follows.\n"
                        )
                    head += (
                        "    # "
                        + (full if cue != "recursive" else "Apply the recursive check to the tail.")
                        + "\n"
                    )
                head += f"""    flat = normalize(value)
    if not flat:
        return False
    if {a}.match(flat):
        return True
    if {b}.search(flat):
        return True
    if flat.startswith("C"):
        if flat.startswith("C-safe"):
            return False
        return True
    if "=" in flat:
        tail = flat.rsplit("=", 1)[-1]
"""
                if cue == "near":
                    head += "        # " + full + "\n"
                s = head + "        if"
                ids = enc.encode(s)
                assert ids[-1] == 413
                ast.parse(s + f" {wrap}(tail):\n            return True\n    return False\n")
                yield dict(family=family, anchored=anchored, cue=cue, names=[wrap, a, b], ids=ids)


def live():
    import os

    from role_live import ROOT, SESSION

    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1" and not (ROOT / "request.json").exists()
    with open("role-rules.jsonl", "w") as f:
        for i, r in enumerate(json.loads(Path("rules.json").read_text())):
            resp = SESSION.post(
                "http://127.0.0.1:18243/generate",
                json=dict(input_ids=r["ids"], sampling_params=dict(max_new_tokens=88, temperature=0)),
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
        assert len(tasks) == len(set(tuple(t["ids"]) for t in tasks)) == 48
        Path(".cache/rules.json").write_text(json.dumps(tasks, separators=(",", ":")))
