"""Single-head swaps and causal transfer of averaged role vectors to new names."""

import sys

from role_live import QSA, idx, sample, stream, trial
from role_trace import ALL, pair, swap


def heads():
    for f in (0, 1):
        for m in sample(f):
            for tag in ["semantic", "binding", "explicit"]:
                i, j = pair(tag, m)
                for layer, hs in [
                    (23, range(16)),
                    (27, [2, 3, 5, 9, 11]),
                    (39, [3, 5, 8, 10, 12, 14]),
                    (16, [25]),
                ]:
                    for h in hs:
                        yield swap(i, j, tag + "_head", "att", [layer], heads=[h])


def stage():
    for f in (2, 3):
        for m in sample(f):
            for tag in ["semantic", "binding", "abstract", "ordinal", "explicit", "remote"]:
                i, j = pair(tag, m)
                for k, span in [("pre", (-4, -1)), ("if", (-2, -1)), ("target", (-1, 0))]:
                    yield swap(i, j, tag + "_" + k, "att", ALL, span)
                for ly in [[23], [27], [39]]:
                    yield swap(i, j, tag + "_attention", "att", ly)
                yield swap(i, j, tag + "_queries", "q", QSA)
                yield swap(i, j, tag + "_gate", "gate", QSA)
                yield swap(i, j, tag + "_early", "att", list(range(24)))


def vectors():
    for f in range(2, 8):
        for m in sample(f) if f < 4 else [(f, k, k, f % 2) for k in (0, 1)]:
            for axis in ["semantic", "ordinal", "words", "explicit", "wrap"]:
                for cue in (
                    ["none", "first", "full"] if axis in ("explicit", "wrap") else ["none", "first"]
                ):
                    i = idx(*m, cue)
                    for label, mode, ls, span in [
                        ("query", "q", QSA, (-1, 0)),
                        ("late", "q", [39], (-1, 0)),
                        ("if", "att", ALL, (-2, -1)),
                        ("earlier", "att", ALL, (-4, -1)),
                        ("mid", "att", list(range(20, 28)), (-1, 0)),
                    ]:
                        for scale in [1, -1] if label == "query" and cue == "none" else [1]:
                            yield dict(
                                id=i,
                                axis=axis,
                                component=label,
                                scale=scale,
                                **trial(
                                    i,
                                    mode,
                                    layers=ls,
                                    span=span,
                                    vector=axis + "-" + mode + ".pt",
                                    scale=scale,
                                ),
                            )


if __name__ == "__main__":
    name = sys.argv[1]
    stream(f"role-{name}.csv", dict(heads=heads, verify=stage, vectors=vectors)[name]())
