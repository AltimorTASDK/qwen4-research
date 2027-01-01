"""Continue the five truncated branches from the first AST pass."""

import json
import os

from role_live import ROOT, SESSION, TASKS


def run():
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1" and not (ROOT / "request.json").exists()
    factor = json.loads((ROOT / "factor.json").read_text())
    with (ROOT / "role-extension.jsonl").open("w") as f:
        for row in (ROOT / "role-samples.jsonl").read_text().splitlines():
            src, i, tokens = json.loads(row)
            if i not in {"base": [460, 574], "factor": [7, 97, 133]}[src]:
                continue
            task = (TASKS if src == "base" else factor)[i]
            reply = SESSION.post(
                "http://127.0.0.1:18243/generate",
                json=dict(
                    input_ids=task["ids"] + tokens,
                    sampling_params=dict(temperature=0, max_new_tokens=64),
                ),
                timeout=180,
            )
            reply.raise_for_status()
            f.write(json.dumps([src, i, reply.json()["output_ids"]], separators=(",", ":")) + "\n")
    print("done extension")


if __name__ == "__main__":
    run()
