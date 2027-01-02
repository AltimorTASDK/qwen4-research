"""Joint interruptions of the path from the noun to the last-layer head pair."""

import json
from pathlib import Path

import proposal_live as live


def rows():
    live.TASKS = json.loads(Path("url.json").read_bytes())
    index = {(r["panel"], r["f"], r["variant"]): i for i, r in enumerate(live.TASKS)}
    for f in range(8):
        for control in ["generic", "other"]:
            ids = [index["same", f, v] for v in ("narrow", control)]
            e = live.TASKS[ids[0]]["ends"]
            b, q = e["A"], e["target"] - 1
            s = dict(early=[0, b + 12], noun=[b - 2, b - 1])
            live.prepare(ids)
            for j in (0, 1):
                for label, mask in [
                    ("free", None),
                    ("drop", [3, 14]),
                    ("keep", [h for h in range(16) if h not in [3, 14]]),
                    ("all", []),
                ]:
                    restore = [] if mask is None else [[[39], q, q + 1, mask, j]]
                    for route, ls in [("free", None), ("gdn", live.GDN), ("qsa", live.QSA), ("all", [])]:
                        pins = [] if ls is None else [[q - 3, q, j, ls]]
                        yield live.test(
                            ids,
                            s,
                            label + "_" + route,
                            j,
                            live.ALL,
                            "early",
                            "noun",
                            pins=pins,
                            restore=restore,
                        )


if __name__ == "__main__":
    live.stream("joint", rows())
