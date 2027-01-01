"""Run the synthetic prefill controls against a private, instrumented server."""

import csv
import json
import os
from pathlib import Path

import requests


def run(repeat=False, named=False):
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1"
    tasks = json.loads(Path("feature-named.json" if named else "feature-prompts.json").read_text())
    job = Path("job.json")
    out = Path("output.json")
    rows = []
    with requests.Session() as session:
        for n, r in enumerate(tasks):
            info = {k: r[k] for k in ["family", "flip", "guard", "cue"]}
            modes = [
                ("base", []),
                ("single", [5]),
                ("trio", [4, 5, 30]),
                ("placebo", [52, 80, 106]),
                ("head17", []),
                ("head22", []),
                ("head16", []),
            ]
            for mode, channels in modes[:1] if repeat or named else modes:
                key = f"named-{n}" if named else f"repeat-{n}" if repeat else len(rows)
                job.write_text(
                    json.dumps(
                        dict(
                            positions=r["positions"],
                            candidates=r["candidates"],
                            edit=mode,
                            channels=channels,
                            key=key,
                        )
                    )
                )
                out.unlink(missing_ok=True)
                res = session.post(
                    "http://127.0.0.1:18243/generate",
                    json=dict(input_ids=r["ids"], sampling_params=dict(temperature=0, max_new_tokens=1)),
                    timeout=120,
                )
                res.raise_for_status()
                data = json.loads(out.read_text())
                job.unlink()
                if mode == "base":
                    z = data["features"]
                    features = {
                        f"c{c}_{k}": z[j][c] for j, k in enumerate(("A", "B", "Q")) for c in [4, 5, 30]
                    }
                item = dict(
                    **info,
                    edit=mode,
                    winner=data["winner"],
                    sample=res.json()["output_ids"][0],
                    **dict(zip(["helper", "first", "second"], r["candidates"])),
                    **dict(zip(["h", "a", "b"], data["logits"])),
                    **dict(zip(["ph", "pa", "pb"], data["probs"])),
                    **(features if mode == "base" else {}),
                )
                rows.append(item)
            if n % 8 == 0:
                print(n, rows[-1], flush=True)
            if n % 8 == 0 or n + 1 == len(tasks):
                with open(
                    "feature-named.csv"
                    if named
                    else "feature-repeat.csv"
                    if repeat
                    else "feature-live.csv",
                    "w",
                    newline="",
                ) as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    import sys

    run("--repeat" in sys.argv, "--named" in sys.argv)
