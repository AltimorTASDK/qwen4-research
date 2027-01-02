"""Interrupt the noun intervention on specific paths in the repeated-draft controls."""

import json
from pathlib import Path

import proposal_live as live


def chain():
    live.TASKS = json.loads(Path("url.json").read_bytes())
    index = {(r["panel"], r["f"], r["variant"]): i for i, r in enumerate(live.TASKS)}
    for f in range(8):
        for control in ["generic", "other"]:
            ids = [index["same", f, v] for v in ("narrow", control)]
            e = live.TASKS[ids[0]]["ends"]
            b, q = e["A"], e["target"] - 1
            s = dict(
                noun=[b - 2, b - 1],
                early=[0, b + 12],
                pre=[q - 3, q],
                indent=[q - 3, q - 1],
                newline=[q - 3, q - 2],
                space=[q - 2, q - 1],
                if_token=[q - 1, q],
                under=[q, q + 1],
                between=[b + 12, q - 3],
            )
            live.prepare(ids)
            for j in (0, 1):

                def transfer(key, pins=(), restore=()):
                    return live.test(
                        ids, s, key, j, live.ALL, "early", "noun", pins=pins, restore=restore
                    )

                yield transfer("noun")
                for key, ls in [("all", live.ALL), ("sparse", live.QSA), ("linear", live.GDN)]:
                    for token in ["pre", "indent", "if_token", "between"]:
                        yield transfer(key + "_" + token, [[*s[token], j, ls]])
                    yield transfer(key + "_out", restore=[[ls, q, q + 1, [], j]])
                    # Only one controlled route from pre into the target is left live.
                    if key != "all":
                        yield transfer(
                            "only_" + key,
                            [
                                [*s["between"], j, []],
                                [*s["pre"], j, live.QSA if key == "linear" else live.GDN],
                            ],
                        )
                for token in ["newline", "space"]:
                    yield transfer("linear_" + token, [[*s[token], j, live.GDN]])
                for label, ls in [
                    ("all", live.QSA),
                    ("early", live.QSA[:6]),
                    ("late", live.QSA[6:]),
                    ("last3", live.QSA[7:]),
                ]:
                    yield transfer("x_" + label, [[q, q + 1, j, ls]])
                for i in [19, 23, 27, 31, 35, 39]:
                    yield transfer("out" + str(i), restore=[[[i], q, q + 1, [], j]])
                for lo, hi in [(0, 19), (20, 23), (24, 27), (28, 31), (32, 35), (36, 39), (20, 39)]:
                    yield transfer(
                        "linear" + str(lo) + "_" + str(hi),
                        [[*s["pre"], j, [i for i in live.GDN if lo <= i <= hi]]],
                    )
                for key, ls in [
                    ("early", live.ALL[:16]),
                    ("middle", live.ALL[16:24]),
                    ("late", live.ALL[24:]),
                ]:
                    yield transfer("writers_" + key, restore=[[ls, q - 3, q, [], j]])


if __name__ == "__main__":
    live.stream("chain", chain())
