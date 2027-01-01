"""Validate published tables and summarize paired controls. Standard library only."""

import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(key):
    with (ROOT / f"feature-{key}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return tuple(r[c] for c in ("family", "flip", "guard", "cue"))


def margin(r):
    return float(r["a"]) - float(r["b"])


def live():
    test = read("test")
    repeat = read("repeat")
    named = read("named")
    assert len(named) == 32 and len(set(map(key, named))) == 32
    assert all(r["winner"] == r["sample"] == r["second"] for r in named)
    assert all(r["winner"] == r["sample"] for r in test + repeat)
    assert len(test) == 896 and len(repeat) == 128
    base = {key(r): r for r in test if r["edit"] == "base"}
    assert len(base) == 128
    for r in named:
        match = base[key(r)[:3] + ("last",)]
        assert all(match[k] == r[k] for k in ("helper", "first", "second"))
        assert match["winner"] != match["second"]
    for (family, flip, guard, cue), r in base.items():
        opposite = base[family, str(1 - int(flip)), guard, cue]
        assert r["first"] == opposite["second"] and r["helper"] == opposite["helper"]
    assert all(r["sample"] == r["helper"] for r in base.values() if r["cue"] == "whole")
    for r in test:
        assert all(math.isfinite(float(r[c])) for c in ("a", "b", "h", "raw", "same"))
        assert all(r[x] == base[key(r)][x] for x in ("first", "second", "helper"))
    for r in repeat:
        r["edit"] = "repeat"
    assert all(all(base[key(r)][k] == r[k] for k in ("a", "b", "h", "sample")) for r in repeat)
    print("server argmax mismatches", sum(r["winner"] != r["sample"] for r in test + repeat))
    output = []
    for cue in ["all", "plain", "whole", "first", "last"]:
        for edit in ["base", "repeat", "single", "trio", "placebo", "head17", "head22", "head16"]:
            rs = [r for r in test + repeat if r["edit"] == edit and (cue == "all" or r["cue"] == cue)]
            assert len(rs) == (128 if cue == "all" else 32)
            assert len(set(map(key, rs))) == len(rs)

            def diff(fn):
                return [fn(r) - fn(base[key(r)]) for r in rs]

            shift = diff(margin)
            record = dict(
                cue=cue,
                edit=edit,
                n=len(rs),
                first=sum(r["winner"] == r["first"] for r in rs),
                second=sum(r["winner"] == r["second"] for r in rs),
                helper=sum(r["winner"] == r["helper"] for r in rs),
                flips=sum(base[key(r)]["winner"] != r["winner"] for r in rs),
                mean_gap=mean(map(margin, rs)),
                change=mean(shift),
                mean_absolute=mean(map(abs, shift)),
                decrease=sum(d < 0 for d in shift),
                increase=sum(d > 0 for d in shift),
                family_decrease=sum(
                    mean(d for d, r in zip(shift, rs) if int(r["family"]) == i) < 0 for i in range(8)
                ),
            )
            for name in ["raw", "same", "same10", "same11", "same12", "same14"]:
                record[name] = "" if edit == "repeat" else mean(float(r[name]) for r in rs)
                record[name + "_change"] = (
                    "" if edit == "repeat" else mean(diff(lambda r: float(r[name])))
                )
            output.append(record)
    with (ROOT / "feature-summary.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    for c in [4, 5, 30]:
        pairs = [float(r[f"c{c}_A"]) - float(r[f"c{c}_B"]) for r in base.values() if r["cue"] == "plain"]
        print("channel", c, "A-B", mean(pairs), "positive", sum(x > 0 for x in pairs), "of", len(pairs))
    print("largest repeat difference", max(abs(margin(r) - margin(base[key(r)])) for r in repeat))


def check():
    live()
    assert len(read("sites")) == 262
    assert len(read("case")) == 3 * 256
    assert len(read("source")) == 192
    assert len(read("value")) == 320
    assert len(read("query")) == 88
    assert len(read("main-case")) == 512
    assert len(read("main-edit")) == 32
    for r in read("source"):
        assert abs(sum(float(r[f"s{k}"]) for k in range(4)) - float(r["ig"])) < 1e-6
    for r in read("case"):
        if r["edit"] == "pair":
            assert float(r["d192"]) > 0 > float(r["d149"]) and float(r["d_url_SC"]) > 0
    for name in ["kv", "patch", "key", "main", "qswap"]:
        for row in read(name):
            p, q = float(row["p_url"]), float(row["p_SC"])
            assert abs(math.log(p / q) - float(row["gap"])) < 1e-4
    m = {r["edit"]: float(r["gap"]) for r in read("main")}
    assert m["edit_top_32"] > 0 > m["edit_rest_32"]
    assert max(float(r["best"]) for r in read("main-null")) < 0
    assert [int(r["same"]) for r in read("main-case")[:2]] == [80, 80]
    assert [int(r["channel"]) for r in read("case-axes")[:2]] == [149, 192]
    for channel, letter in [("45", "s"), ("186", "u")]:
        for form in ("lower", "upper", "title"):
            entries = [
                r
                for r in read("letters-in")
                if r["form"] == form and r["space"] == "0" and r["channel"] == channel
            ]
            assert min(entries, key=lambda r: float(r["mean"]))["initial"] == letter
    assert abs(float(read("main-edit")[0]["total_ig"]) - m["edit"] + m["base"]) < 0.05
    print("feature checks passed")


if __name__ == "__main__":
    check()
