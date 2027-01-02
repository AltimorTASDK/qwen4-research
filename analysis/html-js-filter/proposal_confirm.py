"""Length controls and matched paths for the original wording contrast."""

import sys

import proposal_anchor
from proposal_live import ALL, GDN, QSA, pair, prepare, stream, test, trial
from proposal_routes import truncate


def repeat(live):
    for panel in ("aligned", "far"):
        for f in range(8):
            ids, _ = pair(panel, f)
            for i in ids:
                t = live.TASKS[i]
                seq = t["ids"]
                end = t["ends"]["target"]
                random = (seq[:end] + [1960, 262, 1050, 285] * 4)[: len(seq)]
                for mode, z in [
                    ("clean", seq),
                    ("tail", random),
                    ("first3", random[: end + 3] + seq[end + 3 :]),
                    ("last", seq[: end + 3] + random[end + 3 :]),
                    ("clean2", seq),
                    ("strict", seq[:end]),
                    ("strict2", seq[:end]),
                ]:
                    t["ids"] = z
                    result = trial(i)
                    yield dict(
                        i=i,
                        panel=panel,
                        f=f,
                        variant=t["variant"],
                        mode=mode,
                        gap=result["gap"],
                        pre=result["pre"],
                        p=result["ph"],
                    )
                t["ids"] = seq


def validate(live):
    truncate(live.TASKS)
    for panel, contrast, control in [
        ("aligned", "narrow", "generic"),
        ("far", "narrow", "generic"),
        ("aligned", "narrow", "other"),
        ("aligned", "narrow", "and_generic"),
    ]:
        for f in range(8):
            ids, s = pair(panel, f, contrast, control)
            prepare(ids)
            q = s["under"][0]
            for j in (0, 1):
                for src in ["A", "BC", "body", "tail", "pre", "before"]:
                    yield test(ids, s, "direct", j, ALL, "before", src)
                for src in ["pre", "if_token", "indent"]:
                    yield test(ids, s, "output", j, source=src, mode="output")
                for tag, layers in [("sparse", QSA), ("recurrent", GDN)]:
                    yield test(ids, s, tag, j, layers, "before", "pre")
                    yield test(ids, s, tag, j, layers, "before", "before")
                yield test(ids, s, "query", j, QSA, source="under", mode="query")
                # Transfer every sender except pre, or keep only the pre sender changed.
                yield test(ids, s, "except_pre", j, source=[0, q - 3], clamp="before")
                yield test(ids, s, "except_A", j, source=[s["A"][1], q], clamp="before")
                for layers in ([19], [23], [19, 23], list(range(16, 24))):
                    yield test(ids, s, "receive", j, layers, source="pre", mode="output")
                for layers in ([24, 25, 26], [20, 21, 22], list(range(20, 27))):
                    yield test(ids, s, "pass", j, layers, "before", "pre")


if __name__ == "__main__":
    name = sys.argv[1]
    live = proposal_anchor.setup()
    stream(name, repeat(live) if name == "repeat" else validate(live))
