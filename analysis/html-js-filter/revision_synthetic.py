"""Independent, invented Python naming choices. No replay data required."""

import json

import requests
from tokenizers import Tokenizer

tok = Tokenizer.from_file("/root/model/tokenizer-compat/tokenizer.json")


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def score(suite, pair, order, near, plan, prompt, yes, no):
    a, b = [enc(" if _" + t)[-1] for t in (yes, no)]
    ctx = enc(
        "<|im_start|>user\nWrite Python code for this task.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        + prompt
    )
    assert ctx[-1] == 696 and all(len(enc(" if _" + t)) == 3 for t in [yes, no])
    r = requests.post(
        "http://127.0.0.1:18243/generate",
        json=dict(
            input_ids=ctx,
            return_logprob=True,
            sampling_params=dict(temperature=0, max_new_tokens=1),
            token_ids_logprob=[a, b],
        ),
        timeout=90,
    )
    r.raise_for_status()
    ans = r.json()
    p = {i: s for s, i, _ in ans["meta_info"]["output_token_ids_logprobs"][0]}
    print(
        json.dumps(
            dict(
                suite=suite,
                pair=pair,
                order=order,
                near=near,
                plan=plan,
                gap=p[a] - p[b],
                winner=tok.decode(ans["output_ids"]),
                yes=yes,
                no=no,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for names in [("red", "blue"), ("left", "right"), ("alpha", "beta"), ("good", "ready")]:
        for order, (a, b) in enumerate([names, names[::-1]]):
            for near in ["neither", "old", "new"]:
                prev = (
                    ""
                    if near == "neither"
                    else f"    if _{a if near == 'old' else b}(header):\n        return True\n"
                )
                for plan, intro in [
                    ("old", f"Use _{a} for the payload."),
                    ("new", f"Use _{b} for the payload."),
                    ("simple", f"Use _{a} for the payload. Simpler: use _{b} for the payload."),
                    (
                        "cancel",
                        f"Use _{a} for the payload. Scratch that. Final decision: use _{b} for the payload.",
                    ),
                    ("repeat", f"Use _{a} for the payload. Use _{b} for the payload."),
                ]:
                    s = (
                        f"Validate a packet. {intro}\n\nHere is my draft.\n\n"
                        + "```python\ndef accept(header, payload):\n"
                        + prev
                        + "    if _"
                    )
                    score("packet", names[0], order, near, plan, s, b, a)
