"""Matched seven-token plans in synthetic, non-executable classifier examples."""

import json
from pathlib import Path

from transfer_prepare import encoding

FAMILIES = [
    ("url", "scheme"),
    ("link", "tag"),
    ("file", "type"),
    ("record", "code"),
    ("event", "key"),
    ("item", "label"),
    ("query", "name"),
    ("topic", "color"),
]
CORE = (
    "generic",
    "plain",
    "narrow",
    "paraphrase",
    "ends",
    "has",
    "pattern",
    "has_pattern",
    "first",
    "full",
    "other",
    "wrong",
    "similar",
    "is",
    "neutral",
    "bare",
)
PANELS = (
    "short",
    "padded",
    "rename",
    "explicit",
    "weak",
    "cancel",
    "relocate",
    "repeat",
    "other_target",
    "decoy",
    "single",
)


def variants(noun, next_noun):
    return {
        "generic": ", handle the rest as well.",
        "plain": " and rest needs a closer look.",
        "narrow": f" and rest starts with dangerous {noun}.",
        "paraphrase": f" and rest begins with dangerous {noun}.",
        "ends": f" and rest ends with dangerous {noun}.",
        "has": f" and rest has a dangerous {noun}.",
        "pattern": " and rest starts with dangerous pattern.",
        "has_pattern": " and rest has a dangerous pattern.",
        "first": " and rest passes the first check.",
        "full": " and rest needs the full check.",
        "other": f" and rest starts with dangerous {next_noun}.",
        "wrong": f" and head starts with dangerous {noun}.",
        "similar": f" and rest starts with known {noun}.",
        "is": f" and rest is a dangerous {noun}.",
        "neutral": " and rest has some more text.",
        "bare": " and rest starts with some text.",
    }


def case(e, f, panel, variant):
    name, noun = FAMILIES[f]
    other = FAMILIES[(f + 1) % len(FAMILIES)][1]
    tag = (other if panel == "rename" else noun).upper()
    wrap = f"_{name}_flagged"
    first = f"_{tag}_RE"
    second = f"_{tag}_ANY_RE"
    introductory = f'I need to classify {name} values. Two patterns and a separate prefix rule can flag a value. A nested value can follow "=".'
    condition = ' Let me add: if "=" in flat'
    if panel == "other_target":
        condition = ' For the separate title field: if "=" in title'
    proposal = variants(noun, other)[variant]
    b = f' Simpler: for any value, also test the substring after any "=" occurrence with {name}_flagged.'
    c = f' Let me generalize: flag if {name}_flagged(value) OR {name}_flagged(part after "="). Good.'
    if panel == "cancel":
        b = " Ignore the previous idea." + b
    if panel == "explicit":
        c = f" Final plan: call {wrap} recursively on the tail, including the special prefix and its exception."
    if panel == "weak":
        b, c = " Simpler: also check the tail.", " Good."
    if panel == "single":
        b = ""
    if panel == "repeat":
        c += f" Use {name}_flagged for the suffix too."
    if panel == "relocate":
        introductory += b + c
        b = c = ""
    filler = "".join(
        f"# Group {i} uses the standard format.\n" for i in range(72 if panel == "padded" else 0)
    )
    defs = (
        "When writing the code, keep the rules together.\n\n"
        + chr(96) * 3
        + "python\n"
        + filler
        + "import re\n\n"
    )
    if panel == "decoy":
        defs += f'_{noun.upper()}_EXAMPLE = "amber"\n'
    defs += f'{first} = re.compile("amber")\n{second} = re.compile("violet")\n\n'
    header = f"def {wrap}(value):\n    flat = normalize(value)\n    if not flat:\n        return False\n"
    call = f"    if {first}.match(flat):\n        return True\n"
    anycall = f"    if {second}.search(flat):\n        return True\n"
    rule = '    if flat.startswith("birch"):\n        if flat.startswith("birch-safe"):\n            return False\n        return True\n'
    split = '    if "=" in flat:\n        tail = flat.rsplit("=", 1)[-1]\n'
    parts = dict(
        intro=introductory + condition,
        A=proposal,
        B=b,
        C=c,
        defs="\n\n" + defs,
        header=header,
        first=call,
        second=anycall,
        rule=rule,
        split=split,
        pre="        if",
        target=" _",
        guard=f"{first[1:]}.match(tail):\n            return True\n",
    )
    # Locate boundaries by decoding byte offsets. A trailing punctuation token may merge with a newline.
    text = "".join(parts.values())
    ids = e.encode(text)
    offsets = [0]
    for t in ids:
        offsets.append(offsets[-1] + len(e.decode([t])))
    assert offsets[-1] == len(text)
    ends = {}
    end = 0
    import bisect

    for k, v in parts.items():
        end += len(v)
        ends[k] = bisect.bisect_left(offsets, end)
    assert ends["A"] - ends["intro"] == 7, (panel, variant, proposal, ends)
    q = ends["target"] - 1
    assert ids[q - 1 : q + 1] == [413, 696]
    assert ids[-1] == e.encode("\n")[0]
    names = [e.encode(s)[0] for s in (name, tag, "   ", "       ", " _", " tail")]
    assert ids[q + 1] == names[1]
    return dict(f=f, panel=panel, variant=variant, ids=ids, ends=ends, names=names)


def build():
    e = encoding()
    data = []
    for panel in PANELS:
        for f in range(len(FAMILIES)):
            rows = [
                case(e, f, panel, v)
                for v in (
                    CORE
                    if panel in ("short", "padded", "rename")
                    else ("narrow", "generic", "plain", "first", "full", "has", "pattern", "other")
                )
            ]
            end = rows[0]["ends"]["A"]
            for r in rows:
                assert r["ends"] == rows[0]["ends"] and r["ids"][end:] == rows[0]["ids"][end:]
                assert r["ids"][: end - 7] == rows[0]["ids"][: end - 7]
            data += rows
    out = Path(".cache/proposals.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(
        len(data),
        max(len(r["ids"]) for r in data),
        len(set(tuple(r["ids"]) for r in data)),
        out.stat().st_size,
    )
    print(data[0]["ends"], e.decode(data[2]["ids"]))


if __name__ == "__main__":
    build()
