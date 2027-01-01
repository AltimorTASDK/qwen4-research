"""Test continuation of the label sequence independently of calling a regex."""

import ast
import json
from pathlib import Path


def cases():
    from role_rules import cases as source
    from transfer_prepare import encoding

    enc = encoding()
    for r in source():
        if r["anchored"] or r["cue"] not in ("far", "near"):
            continue
        for abc in ("ABC", "FGH", "AQC", "QMF"):
            for forced in (0, 1):
                s = enc.decode(r["ids"])
                for old, new in zip("ABC", abc):
                    s = s.replace('"' + old + '"', '"' + new + '"').replace(
                        '"' + old + '-safe"', '"' + new + '-safe"'
                    )
                if forced:
                    s += " _"
                ids = enc.encode(s)
                assert ids[-1] == (696 if forced else 413)
                ast.parse(
                    s.rstrip(" _")
                    + f" {r['names'][0]}(tail):\n            return True\n    return False\n"
                )
                yield dict(**{k: v for k, v in r.items() if k != "ids"}, abc=abc, forced=forced, ids=ids)


def live():
    import os

    from role_live import ROOT, SESSION

    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1" and not (ROOT / "request.json").exists()
    with open("role-sequence.jsonl", "w") as fp:
        for i, r in enumerate(json.loads(Path("sequence.json").read_text())):
            resp = SESSION.post(
                "http://127.0.0.1:18243/generate",
                json=dict(input_ids=r["ids"], sampling_params=dict(max_new_tokens=76, temperature=0)),
                timeout=180,
            )
            resp.raise_for_status()
            fp.write(json.dumps([i, resp.json()["output_ids"]], separators=(",", ":")) + "\n")
            fp.flush()
            if i % 8 == 0:
                print(i, flush=True)
    print("done", i + 1)


if __name__ == "__main__":
    import sys

    if "live" in sys.argv:
        live()
    else:
        tasks = list(cases())
        assert len(tasks) == len(set(tuple(t["ids"]) for t in tasks)) == 64
        Path(".cache/sequence.json").write_text(json.dumps(tasks, separators=(",", ":")))
