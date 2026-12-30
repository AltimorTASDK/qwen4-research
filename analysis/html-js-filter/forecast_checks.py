"""Sanity checks. Run with --isolate to also test cache isolation on the target."""

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / f"forecast-{name}.csv").open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    assert data and all(None not in x and None not in x.values() for x in data)
    assert not any(v.lower() in ["nan", "inf", "-inf"] for r in data for v in r.values())
    return data


def checks():
    q = 27760
    lens = read("lens")
    assert len(lens) == 16 * (39 * 4 + 1)
    ctrl = read("controls")
    assert len(ctrl) == 131 * 24 * 6
    s = [x for x in ctrl if x["offset"] == "-1" and x["layer"] == "38"]
    assert len(s) == 131
    props = read("proposals")
    assert [x["proposal"] for x in props if x["proposal"]] == ["_url_dangerous"]
    assert [int(x["t"]) for x in props if x["proposal"]] == [q - 1]
    scan = read("scan")
    assert len(scan) == 4636 and len(props) == sum(int(x["proposes_under"]) for x in scan)
    assert len(props) == 172 and sum(int(x["aligned"]) for x in props) == 104
    assert sum(int(x["conflict"]) for x in props) == 2
    verified = read("verify")
    assert [x["t"] for x in verified] == [x["t"] for x in props]
    assert [(r["t"], r["choice"]) for r in verified if r["bind"] == "1"] == [(str(q - 1), "url")]
    keys = read("keys")
    assert len(keys) == 44
    assert next(r for r in keys if r["steps"] == "1" and r["blocked"] == "match_first")["best"] == "url"
    assert next(r for r in keys if r["steps"] == "3" and r["blocked"] == "def_pair")["best"] == "SC"
    assert len(read("cross")) == 6 * 19
    values = read("values")
    assert len(values) == 90
    for r in values:
        if r["steps"] == "1" and r["key"] == "27641" and r["replacement"] != "SC":
            assert r["best"] == ("SC" if r["mode"] == "K" else "url")
    bound = [r for r in read("binding") if r["bind"] == "1" and r["case"] != "clean"]
    assert len(bound) == 2 and all(r["draft"].startswith("_url_dangerous(tail") for r in bound)
    flags = read("gate")
    print("All name evaluations", len(flags))
    assert len(flags) == 234 and min(float(x["cos35"]) for x in flags) > 0.9997
    assert min(float(x["cos39"]) for x in flags) > 0.9997
    assisted = {int(x["t"]) + 1 for x in scan if x["observed_under"] == "1"}
    for op in (True, False):
        r = [x for x in flags if int(x["token"]) in assisted and (x["operator"] == " if") == op]
        print(
            "if" if op else "other",
            len(r),
            "raw interventions",
            sum(x["base"] != x["intervention"] for x in r),
            "gated interventions",
            sum(x["base"] != x["gated"] for x in r),
        )
        assert sum(x["base"] != x["gated"] for x in r) == int(op)
        for col in ("base", "late", "early3", "early4", "intervention", "gated"):
            print(col, sum(x[col] == x["gold"] for x in r))
    out = read("effect")
    assert out[0]["best"] == "SC" and out[-2]["best"] == "SC"
    (masked,) = [x for x in out if x["case"] == "strongest" and float(x["weight"]) == 0]
    assert masked["draft"].startswith("_url_dangerous(tail):")
    (target,) = [x for x in flags if int(x["token"]) == q]
    assert abs(float(target["intervention_p"]) - float(masked["p_url"])) < 0.005
    post = read("post")
    assert len(post) == 70 and min(float(x["mlp_input_cos"]) for x in post) > 0.9999
    assert min(float(x["moe_cos"]) for x in post) > 0.99
    assert all(abs(float(r["gap"]) + 4.126) < 0.01 for r in post if r["case"] == "base")
    assert all(r["best"] == "SC" for r in post if r["layer"] == "39")
    v = read("mtp")
    assert len(v) == 692
    print("Forecast starts")
    for x in v:
        if int(x["token"]) == q:
            print(
                x["start"],
                x["draft"],
                x["branch_correct"],
                *[round(float(x[k]), 5) for k in ("p_url", "p_SC")],
            )
    assert len(read("extra")) == 120 and len(read("holdout")) == 412
    assert min(float(x["cos"]) for x in read("reads")) > 0.99993
    for kind in ("branches", "handoff", "paths", "mtp-edits", "extensions"):
        read(kind)


def isolate():
    from forecast_draft import cache
    from forecast_lens import T
    from forecast_rollout import run_paths

    buf = cache(T + 2)
    # Fill everything beginning at the starting query with NaNs. Partial groups
    # are rebuilt, and unfinished groups must not contribute any saved states.
    jobs = [(T, i) for i in range(1, 5)]
    for job in jobs:
        first = T - job[1]
        clean = run_paths(buf, [job], pending=696)[0]
        masked = tuple(t.clone() for t in buf)
        for i, arr in enumerate(masked):
            arr[first if i < 3 else first // 4 :] = float("nan")
        isolated = run_paths(masked, [job], pending=696)[0]
        for key in ["gap", "p_url", "p_SC"]:
            assert math.isfinite(isolated[key]) and abs(isolated[key] - clean[key]) < 1e-5, (job, key)
        print(first, "prefix isolation OK", isolated["best"])


if __name__ == "__main__":
    checks()
    if "--isolate" in sys.argv:
        isolate()
