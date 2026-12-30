"""Validate the archived batches and print the paired comparisons in revisions.md."""

import csv
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name, count=None):
    with (ROOT / f"revision-{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and (count is None or len(rows) == count)
    assert all(None not in row and None not in row.values() for row in rows)
    return rows


def matched():
    rows = read("matched", 208)
    vals = {}
    for x in rows:
        name, end = x["name"].rsplit("_", 1)
        assert int(x["offset"]) == [0, 0, 1, 2][int(end)]
        if x["q"] == "27760":
            assert x["best"] == x["output"] == "3423"
            vals.setdefault(name, {})[end] = float(x["gap"])
    assert len(vals) == 13
    print("Edit, mean gap, shifts by ending")
    for name, cases in vals.items():
        assert len(cases) == 4
        shifts = [v - vals["original"][end] for end, v in cases.items()]
        print(name, round(mean(cases.values()), 3), [round(v, 3) for v in shifts])


def synthetic():
    for name, count in [("packet", 120), ("labels", 216), ("markers", 288), ("recall", 384)]:
        rows = read(name, count)
        groups = {}
        for x in rows:
            plan = x["plan"].split("_")[-1] if name in ("markers", "recall") else x["plan"]
            groups.setdefault((x["near"], plan), []).append(x)
        print(name, "group, total, newer, earlier, other, mean gap")
        for group, cases in groups.items():
            counts = Counter(
                "yes" if x["yes"] == x["winner"] else "no" if x["no"] == x["winner"] else "other"
                for x in cases
            )
            print(
                group,
                len(cases),
                counts["yes"],
                counts["no"],
                counts["other"],
                round(mean(float(x["gap"]) for x in cases), 3),
            )


def replay():
    validation = read("validation", 150)
    assert min(float(x["cos"]) for x in validation) > 0.99993
    assert max(abs(float(x["recorded"]) - float(x["reconstructed"])) for x in validation) < 0.011
    direct = read("direct")
    queries = read("queries", 3610)
    print("Query, source, frozen support, support with later queries updated")
    for x in queries:
        if x["layer"] != "39" or x["mask_from"] != "3" or x["mask_through"] != "39":
            continue
        if x["span"] == "baseline":
            assert abs(float(x["support"])) < 1e-5
            continue
        (r,) = [d for d in direct if d["q"] == x["q"] and d["span"] == x["span"]]
        assert abs(float(r["unmasked"]) - float(x["gap"]) - float(x["support"])) < 0.0001
        print(x["q"], x["span"], round(float(r["support"]), 3), round(float(x["support"]), 3))


if __name__ == "__main__":
    assert all(x["best"] == "3423" for x in read("main", 58) if x["q"] == "27760")
    read("controls", 13)
    matched()
    synthetic()
    replay()
