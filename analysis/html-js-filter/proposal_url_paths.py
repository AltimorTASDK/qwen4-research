"""Route the change from the old plan with a prior draft of the same classifier."""

import json
from pathlib import Path

import proposal_live as live


def paths():
    live.TASKS = json.loads(Path("url.json").read_bytes())
    index = {(r["panel"], r["f"], r["variant"]): i for i, r in enumerate(live.TASKS)}
    for f in range(8):
        for control in ["generic", "other"]:
            ids = [index["same", f, v] for v in ("narrow", control)]
            e = live.TASKS[ids[0]]["ends"]
            a, b, q = e["intro"], e["A"], e["target"] - 1
            s = dict(
                A=[a, b],
                noun=[b - 2, b - 1],
                early=[0, b + 12],
                before=[0, q],
                pre=[q - 3, q],
                indent=[q - 3, q - 1],
                if_token=[q - 1, q],
                under=[q, q + 1],
                earlier=[0, q - 3],
                after_A=[b, q],
            )
            live.prepare(ids)
            for j in (0, 1):
                for src in ["before", "A", "pre", "noun", "earlier", "after_A"]:
                    yield live.test(ids, s, "direct", j, live.ALL, "before", src)
                for src in ["noun", "A", "early"]:
                    yield live.test(ids, s, "emit", j, live.ALL, "early", src)
                for mode in ["k", "v"]:
                    yield live.test(ids, s, "kind", j, live.QSA, "early", "noun", mode=mode)
                for src in ["pre", "indent", "if_token"]:
                    yield live.test(ids, s, "readout", j, live.ALL, source=src, mode="output")
                for tag, ls in [("sparse", live.QSA), ("recurrent", live.GDN)]:
                    for src in ["before", "pre"]:
                        yield live.test(ids, s, tag, j, ls, "before", src)
                yield live.test(ids, s, "query", j, live.QSA, source="under", mode="query")
                yield live.test(
                    ids, s, "noun_exclude_pre", j, live.ALL, "early", "noun", pins=[[*s["pre"], j, []]]
                )


if __name__ == "__main__":
    live.stream("urlpaths", paths())
