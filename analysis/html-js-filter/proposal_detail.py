"""Controls and resolution of sender, activation and timing effects."""

import sys

from proposal_live import ALL, QSA, TASKS, pair, prepare, stream, test, trial


def sanity():
    for panel in ("short", "padded", "rename"):
        for f in range(8):
            ids, s = pair(panel, f)
            prepare(ids)
            for side, i in enumerate(ids):
                for mode in [
                    "clean",
                    "truncate",
                    "freeze",
                    "switch",
                    "all_out",
                    "self",
                    "target",
                    "pre",
                    "stop",
                ]:
                    t = TASKS[i]
                    if mode == "truncate":
                        seq = t["ids"]
                        t["ids"] = seq[: s["under"][1]]
                        result = trial(i)
                        t["ids"] = seq
                    elif mode == "clean":
                        result = trial(i)
                    else:
                        cfg = dict(
                            freeze=dict(clamp="prefix"),
                            switch=dict(source="prefix"),
                            all_out=dict(source=[0, len(t["ids"])], mode="output"),
                            self=dict(clamp="before"),
                            target=dict(clamp="before", source="before"),
                            pre=dict(source="pre", mode="output"),
                            stop=dict(source="last", mode="output"),
                        )[mode]
                        result = test(ids, s, "sanity", side, **cfg)
                    yield dict(
                        i=i,
                        mode=mode,
                        **{k: result[k] for k in ["gap", "stop", "pre", "ph", "pr", "ps", "pc", "pu"]},
                    )


def layer_steps(fs, panel="short", contrast="narrow", control="generic"):
    for f in fs:
        ids, s = pair(panel, f, contrast, control)
        prepare(ids)
        for side in (0, 1):
            for layer in QSA:
                for src in ["A", "BC", "body", "tail", "before"]:
                    yield test(ids, s, "single", side, [layer], "before", src)
                for src in ["under", "pre", "last"]:
                    yield test(ids, s, "isolated", side, [layer], source=src, mode="output")
                yield test(ids, s, "qonly", side, [layer], source="under", mode="query")
            for hi in [11, 19, 23, 27, 31, 35]:
                for src in ["A", "before"]:
                    yield test(ids, s, "through", side, ALL[: hi + 1], "before", src)
                    yield test(ids, s, "after", side, ALL[hi + 1 :], "before", src)
            for mode in ["k", "v", "kv"]:
                for src in ["A", "BC", "body", "tail", "before"]:
                    yield test(ids, s, "direct_kv", side, QSA, "before", src, mode=mode)


def contrasts():
    for panel, contrast, control in [
        ("padded", "narrow", "generic"),
        ("rename", "narrow", "generic"),
        ("short", "narrow", "plain"),
        ("short", "narrow", "has"),
        ("short", "narrow", "pattern"),
        ("short", "pattern", "has_pattern"),
    ]:
        for f in range(8):
            ids, s = pair(panel, f, contrast, control)
            prepare(ids)
            for j in [0, 1]:
                for src in ["A", "BC", "body", "tail", "before"]:
                    yield test(ids, s, "direct", j, clamp="before", source=src)
                for src in ["A", "BC", "body", "tail"]:
                    yield test(ids, s, "block", j, clamp=src, source="A", block=True)
                yield test(ids, s, "query", j, QSA, source="under", mode="query")
                yield test(ids, s, "previous", j, source="pre", mode="output")


def pairs_by_layer():
    yield from layer_steps(range(4))


if __name__ == "__main__":
    name = sys.argv[1]
    stream(name, dict(sanity=sanity, layers=pairs_by_layer, contrasts=contrasts)[name]())
