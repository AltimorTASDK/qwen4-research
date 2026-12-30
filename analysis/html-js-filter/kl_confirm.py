"""Repeat selected complete windows with original lengths and chunk boundaries."""

import json
import zipfile
from pathlib import Path

import numpy as np

from kl_run import run


def main():
    assert Path("focus.complete").is_file()
    chosen = {0}
    for name in ("focus", "repeat"):
        rows = Path(name + ".jsonl").read_text().splitlines()
        chosen.update(json.loads(s)["window"] for s in rows)
    jobs = json.loads(Path("kl/jobs.json").read_bytes())
    with zipfile.ZipFile(
        "matched.npz", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as archive:
        for name in ("focus", "repeat"):
            archive.write(name + ".jsonl")
        for j in sorted(chosen):
            for mode in ["null", "pair"] if j == 0 else ["pair"]:
                a, _ = run(jobs[j], mode)
                strength = a[:, :2].max(1)
                print(j, mode, len(a), float(strength.max()), int((strength >= 0.1).sum()), flush=True)
                with archive.open(f"{mode}-{j}.npy", "w") as out:
                    np.lib.format.write_array(out, np.ascontiguousarray(a.T), allow_pickle=False)
    Path("matched.complete").touch()


if __name__ == "__main__":
    main()
