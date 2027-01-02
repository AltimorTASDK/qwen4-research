"""Strict prefix controls for the noun source and the three positions before the underscore."""

import sys

import proposal_anchor
from proposal_live import ALL, GDN, QSA, pair, prepare, stream, test
from proposal_routes import truncate


def experiment():
    for control in ("generic", "other", "and_generic"):
        for f in range(8):
            ids, s = pair("aligned", f, "narrow", control)
            prepare(ids)
            a, b = s["A"]
            q = s["under"][0]
            s.update(
                noun=[b - 2, b - 1],
                op=[a + 2, a + 4],
                period=[b - 1, b],
                start=[a, a + 2],
                modifier=[b - 3, b - 2],
                early=[0, b + 12],
                earlier=[0, q - 3],
                before_noun=[a, b - 2],
                after_noun=[b - 1, b + 12],
            )
            for j in (0, 1):
                for src in ["noun", "period", "modifier", "op", "start", "A", "early"]:
                    # No change to non-selected early senders, including the first 12 positions after A.
                    yield test(ids, s, "emit", j, ALL, "early", src)
                for mode in ["k", "v", "kv"]:
                    yield test(ids, s, "entry", j, QSA, "early", "noun", mode=mode)
                for src in ["noun", "A"]:
                    yield test(ids, s, "only_pre_free", j, ALL, "earlier", src)
                    yield test(ids, s, "direct", j, ALL, "before", src)
                # Transplant only the noun, with the three-token path blocked throughout.
                yield test(
                    ids, s, "noun_exclude_pre", j, ALL, "early", "noun", pins=[[*s["pre"], j, []]]
                )
                yield test(ids, s, "not_noun", j, ALL, "early", "early", pins=[[*s["noun"], j, []]])
                yield test(ids, s, "not_pre", j, ALL, "early", "early", pins=[[*s["pre"], j, []]])
                for ls in [QSA, GDN, QSA[:5], QSA[5:]]:
                    yield test(ids, s, "type", j, ls, "early", "noun")
                for ly in QSA:
                    yield test(ids, s, "one", j, [ly], "early", "noun")


def heads():
    for f in range(4):
        ids, s = pair("aligned", f)
        prepare(ids)
        q = s["under"][0]
        for j in (0, 1):
            for ly in (25, 38):
                for h in range(32):
                    yield test(
                        ids,
                        s,
                        "keep" + str(h),
                        j,
                        [ly],
                        "before",
                        "pre",
                        restore=[[[ly], q, q + 1, [k for k in range(32) if k != h], j]],
                    )


if __name__ == "__main__":
    live = proposal_anchor.setup()
    truncate(live.TASKS)
    name = sys.argv[1]
    stream(name, experiment() if name == "extra" else heads())
