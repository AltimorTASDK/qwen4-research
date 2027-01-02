"""Within-pair replay and progressively wider restore controls for the noun intervention."""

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
            ref = live.prepare(ids)
            for j, i in enumerate(ids):

                def run(tag, **kwargs):
                    return dict(
                        i=i,
                        donor=ids[1 - j],
                        run=tag,
                        side=j,
                        ref=ref[j]["gap"],
                        **live.trial(i, **kwargs),
                    )

                yield run("clean")
                for tag, start in [("target", q), ("tail", q - 3), ("all", 0)]:
                    kwargs = dict(
                        side=j,
                        layers=live.ALL,
                        clamp=[0, b + 12],
                        mode="input",
                        restore=[[live.ALL, start, q + 1, [], j]],
                    )
                    yield run("restore_" + tag, source=[b - 2, b - 1], **kwargs)
                    yield run("identity_" + tag, source=None, **kwargs)
                yield run(
                    "identity_early",
                    side=j,
                    layers=live.ALL,
                    clamp=[0, b + 12],
                    mode="input",
                    source=None,
                )
                yield run("clean2")


if __name__ == "__main__":
    live.stream("null", rows())
