"""Disentangle value retrieval from contextual changes in the keys of repeated identifiers."""

import sys

from proposal_live import prepare, stream, test
from proposal_routes import cross_pair, cross_setup


def discover():
    index = cross_setup()
    for f in range(4):
        for rv in (0, 1):
            ids, s = cross_pair(index, f, f % 2, rv)
            prepare(ids)
            q = s["under"][0]
            for layer, src, mode in [
                (31, "noun", "v"),
                (35, "calls", "k"),
                (35, "definitions", "k"),
                (27, "calls", "k"),
            ]:
                yield test(ids, s, "whole", 0, [layer], "before", src, mode=mode)
                for h in range(16):
                    held = [t for t in range(16) if t != h]
                    # Keep the selected head free and restore the other fifteen at the target.
                    yield test(
                        ids,
                        s,
                        "keep" + str(h),
                        0,
                        [layer],
                        "before",
                        src,
                        mode=mode,
                        restore=[[[layer], q, q + 1, held, 0]],
                    )


def validate(axes):
    index = cross_setup()
    for f in range(4, 8):
        for rv in (0, 1):
            for op in ("starts", "has"):
                ids, s = cross_pair(index, f, 1 - f % 2, rv, op)
                prepare(ids)
                q = s["under"][0]
                for j in (0, 1):
                    for src in ("noun", "calls", "definitions"):
                        for kind in ("k", "v"):
                            yield test(
                                ids, s, op + "_all", j, list(range(3, 40, 4)), "before", src, mode=kind
                            )
                    for layer, src, mode, h in axes:
                        rest = [t for t in range(16) if t != h]
                        yield test(
                            ids,
                            s,
                            op + "_null",
                            j,
                            [layer],
                            "before",
                            src,
                            mode=mode,
                            restore=[[[layer], q, q + 1, [], j]],
                        )
                        for kind in ["v", "k"]:
                            yield test(
                                ids,
                                s,
                                op + "_keep" + str(h),
                                j,
                                [layer],
                                "before",
                                src,
                                mode=kind,
                                restore=[[[layer], q, q + 1, rest, j]],
                            )
                        yield test(ids, s, op + "_whole", j, [layer], "before", src, mode=mode)
                        yield test(
                            ids,
                            s,
                            op + "_drop" + str(h),
                            j,
                            [layer],
                            "before",
                            src,
                            mode=mode,
                            restore=[[[layer], q, q + 1, [h], j]],
                        )


if __name__ == "__main__":
    if sys.argv[1] == "lexheads":
        stream("lexheads", discover())
    else:
        axes = [
            (int(layer), src, mode, int(h))
            for layer, src, mode, h in (arg.split(",") for arg in sys.argv[2:])
        ]
        assert axes
        stream("lexvalid", validate(axes))
