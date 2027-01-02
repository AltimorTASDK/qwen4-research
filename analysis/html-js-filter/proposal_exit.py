"""Test the last sparse readout of the three preceding recurrent inputs."""

import json
import sys
from pathlib import Path

import proposal_live as live


def rows(discover):
    live.TASKS = json.loads(Path("url.json").read_bytes())
    index = {(r["panel"], r["f"], r["variant"]): i for i, r in enumerate(live.TASKS)}
    for f in range(4) if discover else range(4, 8):
        for control in ["generic", "other"]:
            ids = [index["same", f, v] for v in ("narrow", control)]
            e = live.TASKS[ids[0]]["ends"]
            q = e["target"] - 1
            s = dict(
                before=[0, q],
                pre=[q - 3, q],
                under=[q, q + 1],
                early=[0, e["A"] + 12],
                noun=[e["A"] - 2, e["A"] - 1],
            )
            live.prepare(ids)
            for j in (0, 1):

                def hold(layers, hs):
                    return [[layers, q, q + 1, hs, j]]

                def transfer(key, restore):
                    return live.test(ids, s, key, j, live.GDN, "before", "pre", restore=restore)

                yield transfer("pre", [])
                yield transfer("hold_all", hold(live.QSA, []))
                yield transfer("hold_last", hold([39], []))
                yield transfer("hold_prior", hold(live.QSA[:-1], []))
                if discover:
                    for h in range(16):
                        yield transfer("drop" + str(h), hold([39], [h]))
                        yield live.test(
                            ids, s, "query" + str(h), j, [39], source="under", mode="query", heads=[h]
                        )
                else:
                    for name in sys.argv[2:]:
                        hs = list(map(int, name.split(",")))
                        rest = [h for h in range(16) if h not in hs]
                        for tag, mask in [("keep", rest), ("drop", hs)]:
                            yield transfer(tag + name, hold([39], mask))
                            yield live.test(
                                ids,
                                s,
                                "noun_" + tag + name,
                                j,
                                live.ALL,
                                "early",
                                "noun",
                                restore=hold([39], mask),
                            )
                        for mode in ["query", "gate", "qgate"]:
                            yield live.test(
                                ids, s, mode + name, j, [39], source="under", mode=mode, heads=hs
                            )
                    for mode in ["query", "gate", "qgate"]:
                        for ls in [live.QSA, [39], live.QSA[:-1]]:
                            yield live.test(ids, s, mode + "_all", j, ls, source="under", mode=mode)
                    yield live.test(ids, s, "noun", j, live.ALL, "early", "noun")
                    yield live.test(
                        ids, s, "noun_hold", j, live.ALL, "early", "noun", restore=hold([39], [])
                    )
                    yield live.test(
                        ids,
                        s,
                        "noun_linear",
                        j,
                        live.ALL,
                        "early",
                        "noun",
                        pins=[[*s["pre"], j, live.GDN]],
                    )


if __name__ == "__main__":
    live.stream(sys.argv[1], rows(sys.argv[1] == "exit"))
