"""Offline integrity and pairing checks for the archived induction study. Standard library only."""

import json
import math

from role_report import ROOT, bias, group, read


def check():
    sizes = {
        "base": 1312,
        "factor": 384,
        "calibration": 32,
        "discovery": 960,
        "mapped": 448,
        "heads": 672,
        "verify": 432,
        "vectors": 1040,
        "bridge": 896,
        "distance": 224,
        "stage": 384,
        "decode": 17928,
        "edges": 2560,
        "units": 3072,
        "branches": 336,
        "coverage-results": 56,
        "rules-results": 48,
        "sequence-results": 64,
    }
    for name, n in sizes.items():
        rows = read(name)
        assert len(rows) == n, (name, len(rows), n)
        assert all(None not in row and None not in row.values() for row in rows)
    for name, n in [
        ("samples", 336),
        ("extension", 5),
        ("coverage", 56),
        ("rules", 48),
        ("sequence", 64),
    ]:
        data = list(map(json.loads, (ROOT / f"role-{name}.jsonl").read_text().splitlines()))
        assert len(data) == len({tuple(row[:-1]) for row in data}) == n
        assert all(ids and all(0 <= t < 248320 for t in ids) for *_, ids in data)
    base = read("base")
    assert all(i == int(r["id"]) for i, r in enumerate(base))
    for name in (
        "base",
        "calibration",
        "discovery",
        "mapped",
        "heads",
        "verify",
        "vectors",
        "bridge",
        "distance",
        "stage",
    ):
        for r in read(name):
            src = base[int(r["id"])]
            assert all(math.isfinite(float(r[k])) for k in ("a", "b", "h"))
            assert 0 <= sum(float(r[k]) for k in ("ph", "pa", "pb")) <= 1.00001
            if r.get("group") == "noop":
                assert all(r[k] == src[k] for k in ("a", "b", "h", "winner", "ph", "pa", "pb"))
    for name in ("bridge", "distance", "stage"):
        for key, rs in group(read(name), "group", "mode", "lo", "hi", "heads", "change", "id").items():
            a, b = sorted(rs, key=lambda x: x["side"])
            assert [a["side"], b["side"]] == ["0", "1"]
            if name == "distance":
                continue
            x, y = base[int(a["donor"])], base[int(b["donor"])]
            clean = base[int(a["id"])]
            assert all(x[k] == y[k] for k in ("family", "order", "first", "second", "n", "flip"))
            assert (x["cue"] == y["cue"]) == a["group"].startswith("binding")
            assert (x["role"] == y["role"]) == a["group"].startswith("semantic")
            if a["change"] == "aligned":
                assert a["donor"] == a["id"]
                assert bias(a) == bias(clean)
            if a["change"] == "rename":
                assert x["second"] == clean["first"] and x["first"] == clean["second"]
            if a["change"] == "fresh":
                assert set([x["first"], x["second"]]).isdisjoint([clean["first"], clean["second"]])
            if a["change"] == "reorder":
                assert (
                    x["order"] != clean["order"]
                    and x["first"] == clean["first"]
                    and x["second"] == clean["second"]
                )
    assert all(r["agreement"] == "1" and r["semantics"] != "unknown" for r in read("branches"))
    for name in ("coverage", "rules", "sequence"):
        for r in read(name + "-results"):
            assert (r["whole"] == "11100") == bool(int(r["success"]))
            assert (r["whole"] == "?????") == bool(int(r["unknown"]))
    same = [r for r in read("guard-pairs") if r["forced"] == "1" and r["same_regex"] == "1"]
    assert len(same) == 12 and all(r["near"] == "11100" for r in same)
    assert sum(r["far"] == "11100" for r in same) == 2
    assert all(
        r["unknown"] == "0" for n in ("coverage", "rules", "sequence") for r in read(n + "-results")
    )
    for rs in group(read("origin"), "offset", "axis").values():
        assert abs(sum(float(r["ig"]) for r in rs) - float(rs[0]["total"])) < 0.01
    for rs in group(read("experts"), "step").values():
        assert min(float(r["min_cos"]) for r in rs) > 0.99
        assert abs(sum(float(r["ig"]) for r in rs) - float(rs[0]["observed"])) < 0.06
    print("Verified counts, paired swaps, identity controls, branch outcomes and replay attributions.")


if __name__ == "__main__":
    check()
