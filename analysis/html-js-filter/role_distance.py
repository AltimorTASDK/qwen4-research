"""Vary donor source distance independently of the two names. Replay raw query changes."""

import json
from pathlib import Path


def build():
    from transfer_prepare import encoding

    enc = encoding()
    data = json.loads(Path(".cache/roles.json").read_text())
    rows = []
    for family in (2, 3):
        for flip in range(2):
            for role in range(2):
                order = flip ^ (family % 2)
                m = [family, flip, order, role]
                for tag in ["semantic", "binding"]:
                    for side in (0, 1):
                        cue = "prefix" if (role ^ (side if tag == "semantic" else 0)) == 0 else "suffix"
                        body = role ^ (side if tag == "binding" else 0)
                        for change, pos, n in [
                            ("lead", 0, 15),
                            ("gap3", 30, 3),
                            ("gap7", 30, 7),
                            ("gap15", 30, 15),
                            ("gap30", 30, 30),
                            ("middle", 15, 15),
                            ("insert", 30, 15),
                        ]:
                            row = next(
                                x
                                for x in data
                                if x["meta"] == [family, flip, order, body, cue, "000", "near"]
                            )
                            assert row["src"][:3] == [1, 16, 31]
                            filler = "#" + " note" * (n - 2) + "\n\n"
                            if change == "insert":
                                filler = 'def _unused_test(value):\n    return value.startswith("D")\n\n'
                            ids = enc.encode(filler)
                            assert len(ids) == n, (filler, ids)
                            tokens = row["ids"][:pos] + ids + row["ids"][pos:]
                            assert enc.encode(enc.decode(tokens)) == tokens
                            rows.append(
                                dict(
                                    m=m,
                                    tag=tag,
                                    side=side,
                                    change=change,
                                    ids=tokens,
                                    names=row["names"],
                                )
                            )
    Path(".cache/distance.json").write_text(json.dumps(rows, separators=(",", ":")))


def live():
    from role_live import QSA, TASKS, stream, swap, trial
    from role_trace import pair

    def steps():
        for r in json.loads(Path("distance.json").read_text()):
            tag = r["tag"]
            m = r["m"]
            i = pair(tag, m)[0]
            j = len(TASKS)
            TASKS.append(r)
            raw = trial(j, "save")
            yield dict(
                change=r["change"],
                side=r["side"],
                direct=raw["b"] - raw["a"],
                **swap(i, j, tag + "_distance", "q", QSA),
            )

    def stages():
        for f in (2, 3):
            for flip in (0, 1):
                order = flip ^ (f % 2)
                for role in (0, 1):
                    for tag in ["semantic", "binding"]:
                        i = pair(tag, (f, flip, order, role))[0]
                        for rev in [0, 1]:
                            for side, j in enumerate(pair(tag, (f, flip, order ^ rev, role))):
                                for ls in [QSA[:5], [23], [27], QSA[7:], QSA[:6], QSA[6:]]:
                                    yield dict(
                                        change="reorder" if rev else "aligned",
                                        side=side,
                                        **swap(i, j, tag + "_stage", "q", ls),
                                    )

    stream("role-distance.csv", steps())
    stream("role-stage.csv", stages())


if __name__ == "__main__":
    import sys

    if "live" in sys.argv:
        live()
    else:
        build()
