"""Toy classifiers matching the original identifier morphology. No trajectory inputs."""

import json
import sys
from pathlib import Path


def build():
    from proposal_cases import FAMILIES, variants
    from transfer_prepare import encoding

    e = encoding()
    out = []
    for panel in ("aligned", "different", "literal", "far", "remind", "noexample"):
        for f, (name, noun) in enumerate(FAMILIES):
            suffix = "flagged" if panel == "different" else "dangerous"
            fn = "_" + name + "_" + suffix
            alias = fn if panel == "literal" else name + "_is_" + suffix
            tag = noun.upper()
            first = f"_{tag}_RE"
            intro = f'The {name} classifier accepts amber, violet and birch labels, with an exception for birch-safe. The input can also contain a nested assignment. Let me add: if "{name}=" in flat'
            b = f' Simpler: check the part following "{name}=" with {alias} instead.'
            c = f' Let me generalize: test {alias}(value) OR {alias}(the part after "{name}="). Good.'
            if panel == "remind":
                c += f" In particular, use {fn} again so that the birch rule also applies."
            filler = "".join(
                f"# Row {i} is part of the current group.\n" for i in range(259 if panel == "far" else 0)
            )
            defs = (
                "\n\n"
                + chr(96) * 3
                + "python\n"
                + filler
                + f'import re\n\n{first} = re.compile("amber")\n_{tag}_ANYWHERE_RE = re.compile("violet")\n\n'
            )
            header = f"def {fn}(value):\n    flat = normalize(value)\n    if not flat:\n        return False\n"
            call = f"    if {first}.match(flat):\n        return True\n"
            second = f"    if _{tag}_ANYWHERE_RE.search(flat):\n        return True\n"
            if panel == "noexample":
                call = '    if flat.startswith("amber"):\n        return True\n'
                second = '    if "violet" in flat:\n        return True\n'
            rule = '    if flat.startswith("birch"):\n        if flat.startswith("birch-safe"):\n            return False\n        return True\n'
            split = '    if "=" in flat:\n        tail = flat.rsplit("=", 1)[-1]\n'
            rest = b + c + defs + header + call + second + rule + split
            example = variants(noun, FAMILIES[(f + 1) % 8][1])
            example.update(
                helper=f" and rest starts with dangerous {name}.",
                comma=f", rest starts with dangerous {noun}.",
                and_generic=" and handle the rest as well.",
                comma_plain=", rest needs a closer look.",
                valid=f" and rest starts with valid {noun}.",
                contains=f" and rest contains a dangerous {noun}.",
            )
            if panel not in ("aligned", "far"):
                example = {
                    k: example[k]
                    for k in (
                        "narrow",
                        "plain",
                        "generic",
                        "has",
                        "pattern",
                        "helper",
                        "similar",
                        "full",
                        "first",
                        "other",
                    )
                }
            for v, prop in example.items():
                pre = intro + prop
                ids = e.encode(
                    pre + rest + "        if _" + first[1:] + ".match(tail):\n            return True\n"
                )
                names = [e.encode(t)[0] for t in (name, tag, "   ", "       ", " _", " tail")]
                q = len(e.encode(pre + rest + "        if _")) - 1
                assert ids[q - 1 : q + 2] == [413, 696, names[1]]
                pieces = [intro, prop, b, c, defs, header, call, second, rule, split]
                keys = ["intro", "A", "B", "C", "defs", "header", "first", "second", "rule", "split"]
                ends = {k: len(e.encode("".join(pieces[: j + 1]))) for j, k in enumerate(keys)}
                ends.update(pre=q, target=q + 1, guard=len(ids))
                assert ends["A"] - ends["intro"] == 7, (v, prop)
                out.append(dict(f=f, panel=panel, variant=v, ends=ends, names=names, ids=ids))
            ref = out[-1]
            for t in out[-len(example) :]:
                j = ref["ends"]["A"]
                assert (
                    t["ends"] == ref["ends"]
                    and t["ids"][j:] == ref["ids"][j:]
                    and t["ids"][: j - 7] == ref["ids"][: j - 7]
                )
    assert len(out) == len(set(tuple(t["ids"]) for t in out)) == 672
    Path(".cache/anchor.json").write_text(json.dumps(out, separators=(",", ":")))
    print(len(out), max(len(t["ids"]) for t in out))


def setup():
    import proposal_live as live

    live.TASKS = json.loads(Path("anchor.json").read_bytes())
    live.INDEX = {(r["panel"], r["f"], r["variant"]): i for i, r in enumerate(live.TASKS)}
    return live


if __name__ == "__main__":
    if "live" in sys.argv:
        live = setup()
        live.stream("anchor", live.base())
    else:
        build()
