"""Cross A's noun with the name of .match versus .search and swap call order."""

import itertools
import json
import sys
from pathlib import Path

PAIRS = [
    ("url", "scheme", "tag"),
    ("link", "tag", "code"),
    ("file", "type", "name"),
    ("record", "code", "key"),
    ("event", "key", "rule"),
    ("item", "label", "type"),
    ("query", "name", "color"),
    ("topic", "color", "label"),
]


def build():
    from transfer_prepare import encoding

    e = encoding()
    tasks = []
    for f, swapped, reverse in itertools.product(range(8), range(2), range(2)):
        name, x, y = PAIRS[f]
        a, b = (y, x) if swapped else (x, y)
        wrap = "_" + name + "_flagged"
        match, search = "_" + a.upper() + "_RE", "_" + b.upper() + "_RE"
        guard1 = f"    if {match}.match(flat):\n        return True\n"
        guard2 = f"    if {search}.search(flat):\n        return True\n"
        # Fixed definition order within a lexical pair.
        decl = f'_{x.upper()}_RE = re.compile("amber")\n_{y.upper()}_RE = re.compile("violet")\n'
        guards = guard2 + guard1 if reverse else guard1 + guard2
        intro = f'I need to classify {name} values. Two patterns and a separate prefix rule can flag a value. A nested value can follow "=". Let me add: if "=" in flat'
        rest = f' Simpler: for any value, also test the substring after any "=" occurrence with {name}_flagged. Let me generalize: flag if {name}_flagged(value) OR {name}_flagged(part after "="). Good.\n\n'
        code = (
            "When writing the code, keep the rules together.\n\n"
            + chr(96) * 3
            + "python\nimport re\n\n"
            + decl
            + f"""
def {wrap}(value):
    flat = normalize(value)
    if not flat:
        return False
"""
            + guards
            + """    if flat.startswith("birch"):
        if flat.startswith("birch-safe"):
            return False
        return True
    if "=" in flat:
        tail = flat.rsplit("=", 1)[-1]
        if _"""
        )
        names = [
            e.encode(k)[0]
            for k in (name, a.upper(), "   ", "       ", " _", " tail", a.upper(), b.upper())
        ]
        variants = {
            "generic": ", handle the rest as well.",
            "first": " and rest passes the first check.",
            "full": " and rest needs the full check.",
            "plain": " and rest needs a closer look.",
        }
        for op in ("starts with", "ends with", "has a", "includes a"):
            for role, noun in [("match", a), ("search", b), ("absent", "pattern")]:
                variants[op.split()[0] + "_" + role] = f" and rest {op} dangerous {noun}."
        for variant, prop in variants.items():
            prefix = e.encode(intro + prop + rest + code)
            assert prefix[-2:] == [413, 696]
            ids = e.encode(
                intro + prop + rest + code + match[1:] + ".match(tail):\n            return True\n"
            )
            assert ids[: len(prefix)] == prefix and ids[len(prefix)] == names[6]
            assert len(e.encode(prop)) == 7
            tasks.append(
                dict(
                    f=f,
                    swapped=swapped,
                    reverse=reverse,
                    variant=variant,
                    ids=ids,
                    names=names,
                    ends=dict(
                        target=len(prefix), intro=len(e.encode(intro)), A=len(e.encode(intro + prop))
                    ),
                )
            )
        ref = tasks[-1]
        for r in tasks[-len(variants) :]:
            assert (
                r["ends"] == ref["ends"] and r["ids"][r["ends"]["A"] :] == ref["ids"][ref["ends"]["A"] :]
            )
    assert len(tasks) == len(set(tuple(t["ids"]) for t in tasks)) == 512
    Path(".cache/cross.json").write_text(json.dumps(tasks, separators=(",", ":")))
    print(len(tasks))


def live():
    import proposal_live as live

    live.TASKS = json.loads(Path("cross.json").read_text())

    def run():
        for i, r in enumerate(live.TASKS):
            yield dict(i=i, **{k: r[k] for k in ("f", "swapped", "reverse", "variant")}, **live.trial(i))

    live.stream("cross", run())


if __name__ == "__main__":
    if "live" in sys.argv:
        live()
    else:
        build()
