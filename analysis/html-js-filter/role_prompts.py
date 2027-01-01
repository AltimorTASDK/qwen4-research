"""Controlled decisions about a suffix with two component checks and a wrapper."""

import ast
import json
from itertools import product

from transfer_prepare import HERE, encoding

NAMES = [
    "audit alpha beta",
    "valid event token",
    "check path code",
    "parse gamma delta",
    "url red green",
    "process top bottom",
    "match left right",
    "scan name text",
]
ROLES = [
    "prefix",
    "suffix",
    "first",
    "second",
    "full",
    "recursive",
    "same",
    "starts",
    "ends",
    "both",
    "none",
]


def example(enc, family, flip, order, role, cue, shape="000", where="near"):
    # Name spelling, definition order and which earlier call implements prefix are independent.
    helper, a, b = NAMES[family].split()
    if flip:
        a, b = b, a

    def fn(name):
        return "_" + name + "_test"

    def test(name, is_prefix):
        return f"def {fn(name)}(value):\n" + (
            '    return value.startswith("A")\n\n' if is_prefix else '    return value.endswith("Z")\n\n'
        )

    defs = [test(a, not role), test(b, role)]
    if order:
        defs.reverse()
    prefix = "".join(defs)
    lead = f"def {fn(helper)}(value):\n"
    middle = "    flat = normalize(value)\n    if not flat:\n        return False\n"

    def guard(name, bit):
        condition = fn(name) + "(flat)"
        if bit == "1":
            condition = "( " + condition + " )"
        if bit == "2":
            condition = " " + condition + " "
        return f"    if {condition}:\n        return True\n"

    calls = guard(a, shape[0]) + guard(b, shape[1])
    tail = '    if "=" in flat:\n        tail = flat.rsplit("=", 1)[-1]\n'
    comment = dict(
        none="",
        starts="Check only how the tail begins.",
        ends="Check only how the tail ends.",
        both="Apply both checks to the tail.",
        direct=f"Apply {fn(b)} to the tail.",
        all="The tail must pass through the same validation as the whole value.",
        narrow="The tail only needs the check for the start of the value.",
        composite="The tail needs both the start and end checks.",
        selfcall="Run the full check recursively on the remaining text.",
        alpha="Check only for an initial A on the tail.",
        omega="Check only for a final Z on the tail.",
    )
    instruction = comment.get(cue, f"Apply the {cue} check to the tail.")
    c = "# " + instruction + "\n" if instruction else ""
    before = prefix + lead + ("    " + c if where == "far" else "")
    partial = before + middle + calls + tail
    if where == "near" and c:
        partial += "        " + c
    q = "        if " + ["", "( ", " "][int(shape[2])] + "_"
    src = partial + q
    ids = enc.encode(src)
    ci = [enc.encode(x) for x in [helper, a, b]]
    assert all(len(k) == 1 for k in ci)
    names = [k[0] for k in ci]
    pos = [i for i in range(len(ids) - 1) if ids[i] == 696 and ids[i + 1] in names]
    pos = pos[:5]
    assert len(pos) == 5 and [ids[i + 1] for i in pos[2:]] == names and ids[-1] == 696, (
        cue,
        pos,
        names,
        src,
    )
    # Force the same function-call surface at each choice, and check valid completions.
    for name in (helper, a, b):
        completion = (
            src
            + name
            + "_test(tail)"
            + (" )" if shape[2] == "1" else "")
            + ":\n            return True\n    return False\n"
        )
        ast.parse(completion)
        assert enc.encode(completion)[: len(ids)] == ids
    desc = [family, flip, order, role, cue, shape, where]
    return dict(meta=desc, ids=ids, names=names, src=pos)


def tasks(enc):
    records = []
    for f, flip, order, role in product(range(4), range(2), range(2), range(2)):
        for cue in ROLES + ["direct", "selfcall", "composite", "alpha", "omega"]:
            records.append(example(enc, f, flip, order, role, cue))
        for cue in [
            "prefix",
            "suffix",
            "first",
            "second",
            "full",
            "recursive",
            "all",
            "narrow",
            "composite",
        ]:
            records.append(example(enc, f, flip, order, role, cue, where="far"))
        for bits in [
            "100",
            "101",
            "010",
            "011",
            "200",
            "201",
            "020",
            "021",
            "120",
            "121",
            "210",
            "211",
            "001",
        ]:
            records.append(example(enc, f, flip, order, role, "none", bits))
    # Additional names held out of mechanistic discovery.
    for f, flip in product(range(4, 8), range(2)):
        for cue in [
            "prefix",
            "suffix",
            "first",
            "second",
            "full",
            "recursive",
            "same",
            "none",
            "both",
            "selfcall",
            "starts",
            "ends",
        ]:
            records.append(example(enc, f, flip, flip, f % 2, cue))
    return records


if __name__ == "__main__":
    enc = encoding()
    records = tasks(enc)
    target = HERE / ".cache/roles.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(records, separators=(",", ":")))
    print(len(records), len(set(tuple(r["ids"]) for r in records)), target.stat().st_size)
    for i in [0, 1, 2, 4, 10, 16, 17, 25]:
        r = records[i]
        print(i, r["meta"], len(r["ids"]), r["src"], [enc.decode([a]) for a in r["ids"][-12:]])
    print(enc.decode(records[0]["ids"]))
