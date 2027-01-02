"""Separate earlier causal senders from direct consumers of the revised text."""

import sys

import torch

from proposal_live import ALL, QSA, pair, prepare, stream, test, trial


def paths(panel="short", fs=range(8), contrast="narrow", control="generic"):
    for f in fs:
        ids, s = pair(panel, f, contrast, control)
        prepare(ids)
        a, b = s["A"]
        q = s["under"][0]
        cuts = [
            b,
            s["B"][1],
            s["C"][1],
            s["defs"][1],
            s["header"][1],
            s["calls"][1],
            s["rule"][1],
            q - 3,
            q - 1,
            q,
        ]
        for j in (0, 1):
            # Freeze the source side of a causal cut. Other rows remain free.
            for k, end in enumerate(cuts):
                for reverse, span in [("left", [a, end]), ("right", [end, q])]:
                    if span[0] != span[1]:
                        yield test(ids, s, reverse + str(k), j, clamp="before", source=span)
            # Swapping attention inputs up to six positions past A also carries n-gram spillover.
            for n in (0, 1, 3, 6, 12):
                yield test(ids, s, "spill" + str(n), j, source=[a, b + n])
            for u in range(7):
                yield test(ids, s, "emit" + str(u), j, clamp="A", source=[a + u, a + u + 1])
                yield test(ids, s, "read" + str(u), j, clamp="before", source=[a + u, a + u + 1])
            # Donor through A + 6, then recipient on the designated sender group at all layers.
            for span in ["BC", "body", "pre", "tail", "under", "decision", "guard", "calls"]:
                yield test(ids, s, "block", j, source=[a, b + 6], clamp=span, block=True)
            # Retain the A change on one attention type only. All subsequent layers run normally.
            for tag, ls in [("qsa", QSA), ("gdn", [x for x in ALL if x not in QSA])]:
                yield test(ids, s, tag, j, ls, clamp=[0, b + 6], source=[0, b + 6])
            # Transfer only K or only V from the two previous regex calls or the definition.
            for span in ["header", "calls", "A", "BC", "tail"]:
                for mode in ["k", "v"]:
                    yield test(ids, s, "addr", j, QSA, clamp="before", source=span, mode=mode)


def edge():
    torch.set_num_threads(2)
    for panel in ["short", "rename", "padded"]:
        for f in range(8):
            ids, s = pair(panel, f)
            visits = []
            for side, i in enumerate(ids):
                trial(i, save=side, snap="edge")
                visits.append(torch.load("edge.pt", map_location="cpu", weights_only=True)["edges"])
            d = visits[0] - visits[1]
            for group in ["A", "BC", "header", "calls", "rule", "split", "pre", "under"]:
                a, b = s[group]
                for name, t in [("mass", visits[0]), ("diff", d)]:
                    # Store one mean per layer/head/position across naming families.
                    t = t[:, :, :, a:b].sum(-1)
                    if f == 0 and group == "A" and name == "mass":
                        accum = {}
                    accum[group, name] = accum.get((group, name), 0) + t / 8
        for k, layer in enumerate(QSA):
            for pos, label in enumerate(("if", "underscore", "end")):
                for h in range(16):
                    yield dict(
                        panel=panel,
                        layer=layer,
                        at=label,
                        head=h,
                        **{
                            g + "_" + n: round(float(arr[k, pos, h]), 7) for (g, n), arr in accum.items()
                        },
                    )


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "held":
        import proposal_anchor

        proposal_anchor.setup()
        stream(name, paths("aligned"))
    elif name == "route":
        stream(name, paths())
    elif name == "edges":
        stream(name, edge())
