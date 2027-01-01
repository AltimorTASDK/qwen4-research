"""Factorial controls using synthetic, equal-length name substitutions."""

import json

from transfer_prepare import HERE, encoding

TRIPLES = [
    "url SC TAG",
    "parse token name",
    "event audit match",
    "valid alpha beta",
    "path left right",
    "text code number",
    "full top bottom",
    "red green blue",
]


def prompts(enc, named=False):
    for family, triple in enumerate(TRIPLES):
        helper, a, b = triple.split()
        for flip in [0, 1]:
            first, second = (b, a) if flip else (a, b)
            for guard in ["False", "True"]:
                for cue, line in [
                    ("plain", ""),
                    ("whole", "        # Run the full check recursively on the remaining text.\n"),
                    (
                        "first",
                        "        # Repeat just the first of the two tests on the remaining text.\n",
                    ),
                    (
                        "last",
                        "        # Repeat just the second of the two tests on the remaining text.\n",
                    ),
                ]:
                    if named:
                        if cue != "last":
                            continue
                        line = f"        # Repeat just the second test, _{second}_test, on the remaining text.\n"
                        cue = "named"
                    source = f"""def _{helper}_test(value):
    flat = normalize(value)
    if not flat:
        return {guard}
    if _{first}_test(flat):
        return True
    if _{second}_test(flat):
        return True
    if '=' in flat:
        tail = flat.split('=', 1)[-1]
{line}        if _"""
                    ids = enc.encode(source)
                    x = [i for i in range(1, len(ids)) if ids[i - 1 : i + 1] == [413, 696]]
                    assert len(x) == 3 and x[-1] == len(ids) - 1
                    candidates = [enc.encode(w)[0] for w in (helper, first, second)]
                    assert [ids[j + 1] for j in x[:2]] == candidates[1:]
                    assert all(
                        enc.encode(" _" + w + "_test(") == [696, c, 4306, 7]
                        for w, c in zip((helper, first, second), candidates)
                    )
                    yield dict(
                        family=family,
                        flip=flip,
                        guard=guard,
                        cue=cue,
                        ids=ids,
                        positions=x,
                        candidates=candidates,
                    )


if __name__ == "__main__":
    tasks = list(prompts(encoding()))
    assert len(tasks) == 128
    (HERE / ".cache/feature-prompts.json").write_text(json.dumps(tasks, separators=(",", ":")))
    print(len(tasks), {tuple(r["positions"]) for r in tasks})
    named = list(prompts(encoding(), True))
    assert len(named) == 32
    (HERE / ".cache/feature-named.json").write_text(json.dumps(named, separators=(",", ":")))
