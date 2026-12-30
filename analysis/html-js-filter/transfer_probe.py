"""Separate live checks before the scan. Restore the original Q matrix at the end."""

import json
from pathlib import Path

import numpy as np
import requests

control = Path("probe.txt")


def probe():
    ids = np.load("transfer/23.npy").tolist() + [696]
    assert len(ids) == 27761
    vocab = json.loads(Path("transfer/vocab.json").read_bytes())
    # Each matched input is the same length. Move a fixed number of blank
    # comment lines between two locations. Do not execute any transcript text.
    spacer = [vocab.index(s) for s in ["   ", " #", " --", "\n"]]

    def variants():
        for scale in [0, 6, 9, 0]:
            for pos in (27760, 27641, 27656, 25826):
                assert ids[pos] == 696
                yield scale, pos, "base", ids[: pos + 1]
        for n in [0, 1, 2, 4, 8, 12, 16]:
            yield (
                0,
                27760,
                "shift" + str(4 * n),
                ids[:27639] + spacer * n + ids[27639:27654] + spacer * (16 - n) + ids[27654:],
            )
        yield 0, 27760, "reorder", ids[:27639] + ids[27654:27671] + ids[27639:27654] + ids[27671:]

    out = Path("live.jsonl")
    with out.open("w") as log:
        for scale, pos, label, context in variants():
            if scale and not Path("address-main-39.pt").exists():
                from transfer_derive import derive

                derive()
            control.write_text(str(scale))
            args = dict(
                input_ids=context,
                return_logprob=True,
                top_logprobs_num=6,
                logprob_start_len=len(context) - 1,
                sampling_params=dict(temperature=0, max_new_tokens=9),
            )
            r = requests.post("http://127.0.0.1:18243/generate", json=args, timeout=360)
            r.raise_for_status()
            v = r.json()
            meta = v["meta_info"]
            record = dict(
                scale=scale,
                t=pos,
                variant=label,
                ids=v["output_ids"],
                first=meta["output_top_logprobs"][0],
                cached=meta.get("cached_tokens"),
            )
            print(json.dumps(record), file=log, flush=True)
            print(record, flush=True)


if __name__ == "__main__":
    try:
        probe()
    finally:
        control.unlink(missing_ok=True)
