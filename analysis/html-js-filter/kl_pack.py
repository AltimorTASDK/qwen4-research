"""Pack finished windows into independent, lossless, restartable groups for transfer."""

import json
import time
import zipfile
from pathlib import Path

import numpy as np

STEP = 16


def pack():
    jobs = json.loads(Path("kl/jobs.json").read_bytes())
    for start in range(0, len(jobs), STEP):
        name = Path(f"group-{start:03}.npz")
        if name.exists():
            continue
        stop = min(len(jobs), start + STEP)
        while not Path(f"klout/{stop - 1}.npy").exists():
            time.sleep(3)
        with zipfile.ZipFile(
            name.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
        ) as z:
            if start == 0:
                z.write("klout/verify.json", "verify.json")
            for j in range(start, stop):
                z.write(f"klout/{j}.json", f"{j}.json")
                a = np.load(f"klout/{j}.npy")
                # Transposing contiguous columns improves compression without rounding.
                with z.open(f"{j}.npy", "w") as f:
                    np.lib.format.write_array(f, np.ascontiguousarray(a.T), allow_pickle=False)
        name.with_suffix(".tmp").replace(name)
        print(name, name.stat().st_size, flush=True)


if __name__ == "__main__":
    pack()
