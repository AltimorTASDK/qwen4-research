"""Transfer matching role or code contrasts to fixed positions at the query."""

import sys

from role_live import QSA, TASKS, idx, sample, stream, swap

GDN = [i for i in range(40) if i not in QSA]
ALL = list(range(40))
TAGS = ["wrap", "semantic", "binding", "syntax"]


def pair(tag, m):
    f, flip, order, role = m
    if tag == "binding":
        # Fixed instruction. Change the two implementations, leaving every name fixed.
        return [idx(f, flip, order, r, "prefix" if not role else "suffix") for r in (role, 1 - role)]
    if tag == "syntax":
        # Favor the second call's syntax rather than the first with the same task and target.
        return [idx(*m, "none", shape) for shape in ("010", "100")]
    if tag == "semantic":
        cues = ["prefix", "suffix"][:: 1 - 2 * role]
    if tag == "abstract":
        cues = ["starts", "ends"][:: 1 - 2 * role]
    if tag == "wrap":
        cues = ["first", "full"]
    if tag == "explicit":
        cues = ["first", "recursive"]
    if tag == "ordinal":
        cues = ["first", "second"]
    if tag == "remote":
        return [idx(*m, cue, where="far") for cue in ("first", "full")]
    return [idx(*m, cue) for cue in cues]


def discovery():
    for f in (0, 1):
        for m in sample(f):
            for tag in TAGS:
                i, j = pair(tag, m)
                assert TASKS[i]["ids"][-4:] == TASKS[j]["ids"][-4:]
                # Only the named target positions are replaced. All later computation is live.
                for label, span in [
                    ("newline", (-4, -3)),
                    ("indent", (-3, -2)),
                    ("if", (-2, -1)),
                    ("before", (-4, -1)),
                    ("trail", (-9, -1)),
                    ("target", (-1, 0)),
                ]:
                    yield swap(i, j, tag + "_" + label, "att", ALL, span)
                for end in [7, 11, 15, 19, 23, 27, 31, 35, 37]:
                    yield swap(i, j, tag + "_through", "att", ALL[: end + 1])
                for label, ls in [("qsa", QSA), ("gdn", GDN)]:
                    yield swap(i, j, tag + "_" + label, "att", ls)
                for mode in ["q", "gate", "qgate"]:
                    yield swap(i, j, tag + "_project", mode, QSA)
                for low in range(0, 40, 4):
                    yield swap(i, j, tag + "_block", "att", ALL[low : low + 4])


def mapped():
    # Locations where source spelling is stable and many early queries are plausible.
    for f in (0, 1):
        for m in sample(f):
            for tag in TAGS:
                i, j = pair(tag, m)
                for layer in QSA[3:]:
                    yield swap(i, j, tag + "_single", "att", [layer])
                    yield swap(i, j, tag + "_single", "q", [layer])


if __name__ == "__main__":
    mode = sys.argv[1]
    stream(f"role-{mode}.csv", dict(discovery=discovery, mapped=mapped)[mode]())
