"""Strict underscore decisions in synthetic classifiers sharing the original two initials."""

import json
import sys
from pathlib import Path


def build():
    from transfer_prepare import encoding

    e = encoding()
    ref = json.loads(Path(".cache/anchor.json").read_bytes())
    original = {r["variant"]: r for r in ref if r["panel"] == "aligned" and r["f"] == 0}
    varied = [
        "narrow",
        "generic",
        "plain",
        "has",
        "other",
        "pattern",
        "and_generic",
        "comma",
        "ends",
        "similar",
    ]
    fence = chr(96) * 3

    def draft(regex, helper):
        return (
            f"An earlier implementation used these checks.\n{fence}python\n"
            f"def _{helper}_dangerous(value):\n    flat = normalize(value)\n"
            f"    if _{regex}_RE.match(flat):\n        return True\n"
            f"    if _{regex}_ANYWHERE_RE.search(flat):\n        return True\n"
            '    if flat.startswith("birch"):\n        return not flat.startswith("birch-safe")\n'
            f"    return False\n{fence}\n\n"
        )

    rows = []
    for f, lead in enumerate(
        [
            "Review the classifier.",
            "Consider the implementation below.",
            "This is a design sketch.",
            "Check an example.",
            "Consider the current rules.",
            "I will write the next version.",
            "Now consider a second pass.",
            "I will review the logic.",
        ]
    ):
        notes = "".join(
            f"# Example {j} belongs to the current group.\n"
            for j in range([0, 1, 4, 10, 20, 40, 70, 100][f])
        )
        for panel, prior in [
            ("none", ""),
            ("same", draft("SCHEME", "url")),
            ("different", draft("TARGET", "item")),
            ("alias", draft("SCHEME", "item")),
        ]:
            for v in varied:
                r = original[v]
                text = e.decode(r["ids"][: r["ends"]["target"]])
                k = text.index("Let me add:")
                j = text.index(fence + "python")
                left = lead + "\n\n" + prior + text[:k]
                right = text[k:j] + fence + "python\n" + notes + text[j + len(fence + "python\n") :]
                tokens = e.encode(left + right)
                a = right.index(" in flat") + len(" in flat")
                start = len(e.encode(left + right[:a]))
                assert tokens[start : start + 7] == r["ids"][r["ends"]["intro"] : r["ends"]["A"]]
                assert tokens[-2:] == [413, 696]
                rows.append(
                    dict(
                        f=f,
                        panel=panel,
                        variant=v,
                        ids=tokens,
                        names=r["names"],
                        ends=dict(intro=start, A=start + 7, target=len(tokens)),
                    )
                )
            for row in rows[-len(varied) :]:
                assert (
                    row["ends"] == rows[-1]["ends"]
                    and row["ids"][start + 7 :] == rows[-1]["ids"][start + 7 :]
                )
    assert len(set(tuple(t["ids"]) for t in rows)) == 320
    Path(".cache/url.json").write_text(json.dumps(rows, separators=(",", ":")))
    print(len(rows), max(len(t["ids"]) for t in rows))


def live():
    import proposal_live as live

    live.TASKS = json.loads(Path("url.json").read_bytes())

    def rows():
        for i, t in enumerate(live.TASKS):
            r = live.trial(i)
            yield dict(
                i=i,
                panel=t["panel"],
                f=t["f"],
                variant=t["variant"],
                n=len(t["ids"]),
                start=t["ends"]["intro"],
                **{k: r[k] for k in ("gap", "pre", "ph", "pr", "pu", "next_name")},
            )

    live.stream("url", rows())


if __name__ == "__main__":
    if "live" in sys.argv:
        live()
    else:
        build()
