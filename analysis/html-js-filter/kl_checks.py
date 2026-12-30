"""Link the selected repeats to the full scan and check the derived summaries."""

import csv
import json
import sys
import zipfile
from collections import defaultdict

import numpy as np

from kl_read import COLUMNS, DATA, HERE, INVENTORY, JOBS, windows
from kl_report import save


def read(name):
    with (HERE / ("kl-" + name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def target():
    from transfer_prepare import encoding

    _, m, a = next(windows(0, 1))
    assert m["i"] == 23 and m["first"] == 0
    enc = encoding()
    rows = []
    for t in [25826, 27641, 27656, *range(27756, 27762), 27782]:
        r = a[:, t]
        rows.append(
            dict(
                t=t,
                base=repr(enc.decode([int(r[4])])),
                edit=repr(enc.decode([int(r[5])])),
                base_p=float(np.exp(r[6])),
                edit_p=float(np.exp(r[7])),
                **dict(zip(COLUMNS, map(float, r))),
            )
        )
    assert a[4, 27760] == 3423 and a[5, 27760] == 1050
    assert np.all(a[4:6, [27641, 27656]] == 3423)
    save(HERE, "target", rows)


def repeats():
    cases = []
    with zipfile.ZipFile(DATA / "matched.npz") as archive:
        files = {key: archive.read(key + ".jsonl").decode() for key in ("repeat", "focus")}
    for label in ["repeat", "focus"]:
        for s in files[label].splitlines():
            d = json.loads(s)
            j = d["window"]
            i = d["i"]
            t = d["first"]
            _, m, a = next(windows(j, j + 1))
            assert m["i"] == i and m["start"] == d["start"] and t + 1 == d["stop"]
            orig = np.array(d["orig"])
            b = np.array(d["repeat"])
            np.testing.assert_equal(a[:, t - m["first"]], orig)
            assert abs(b[6] - d["server"][0]) < 1e-4
            x, y = orig[:2].max(), b[:2].max()
            cases.append(
                dict(
                    set=label,
                    id=i,
                    task=INVENTORY[i]["task"],
                    t=t,
                    window=j,
                    max_kl=x,
                    retest_max=y,
                    fwd=orig[0],
                    rev=orig[1],
                    retest_fwd=b[0],
                    retest_rev=b[1],
                    base=int(orig[4]),
                    edit=int(orig[5]),
                    retest_base=int(b[4]),
                    retest_edit=int(b[5]),
                    both_flagged=int(min(x, y) >= 0.1),
                    same_winners=int((orig[4:6] == b[4:6]).all()),
                    p_base=np.exp(orig[6]),
                    p_edit=np.exp(orig[7]),
                    new_p_base=np.exp(b[6]),
                    new_p_edit=np.exp(b[7]),
                )
            )
    assert len(cases) == len({(r["id"], r["t"]) for r in cases}) == 26
    save(HERE, "repeats", cases)
    for label in ["repeat", "focus"]:
        rs = [r for r in cases if r["set"] == label and r["id"] != 23]
        print(
            label,
            len(rs),
            "remain flagged",
            sum(r["both_flagged"] for r in rs),
            "same winners",
            sum(r["same_winners"] for r in rs),
        )


def check_tables():
    rows = read("transcripts")
    events = read("flags")
    totals = {r["group"]: r for r in read("summary")}
    assert len(rows) == len(INVENTORY) == 67
    assert all(
        int(r["positions"]) == int(ref["tokens"]) and r["task"] == ref["task"]
        for r, ref in zip(rows, INVENTORY)
    )
    n = sum(int(r["positions"]) for r in rows)
    assert n == 36622356 == int(totals["all"]["positions"])
    assert int(totals["all"]["valid"]) == n - len(rows)
    assert len(read("windows")) == len(JOBS) == 248
    assert len(events) == len({(r["id"], r["t"]) for r in events}) == int(totals["all"]["flags"])
    assert sum(int(r["flags"]) for r in rows) == len(events)
    assert sum(int(r["flag_flips"]) for r in rows) == sum(int(r["flip"]) for r in events)
    expected = sum(int(r["assistant_flags"]) for r in rows)
    assert (
        sum(r["role"] in ["reasoning", "answer"] for r in events)
        == expected
        == int(totals["assistant"]["flags"])
    )
    assert all(
        float(r["max_kl"]) == max(float(r["forward"]), float(r["reverse"])) >= 0.1 for r in events
    )
    assert any(
        r["task"] == "html-js-filter" and r["t"] == "27760" and r["edit_id"] == "1050" for r in events
    )
    for key in ["sum_fwd", "sum_rev", "base_nll", "edit_nll", "fp32_delta"]:
        np.testing.assert_allclose(
            sum(float(r[key]) for r in rows), float(totals["all"][key]), rtol=1e-7
        )
    print(n, "positions", len(events), "flagged", expected, "on assistant targets")


def bootstrap():
    # Cluster related attempts together. Hold out the entire task used for the fit.
    groups = defaultdict(lambda: np.zeros(6))
    for r in read("transcripts"):
        task = r["task"].split("/earlier/")[0].removeprefix("initial-5090/")
        if task == "html-js-filter":
            continue
        n = int(r["assistant"])
        groups[task] += np.array(
            [
                n,
                float(r["assistant_delta"]) * n,
                int(r["assistant_flags"]),
                int(r["valid"]),
                float(r["edit_nll"]) - float(r["base_nll"]),
                int(r["flags"]),
            ]
        )
    a = np.stack(list(groups.values()))
    count = len(a)
    rng = np.random.default_rng(1511)
    draws = a[rng.integers(0, count, (10000, count))].sum(1)
    total = a.sum(0)
    records = []
    for role, start in [("assistant", 0), ("all", 3)]:
        v = draws[:, start + 1] / draws[:, start]
        q = np.quantile(v, [0.025, 0.975])
        result = dict(
            group=role,
            tasks=count,
            scored=int(total[start]),
            nll_increased_tasks=int((a[:, start + 1] > 0).sum()),
            delta_nll=total[start + 1] / total[start],
            p025=q[0],
            p975=q[1],
        )
        records.append(result)
        print(result)
    save(HERE, "bootstrap", records)


if __name__ == "__main__":
    check_tables()
    bootstrap()
    if "--tables" not in sys.argv:
        target()
        repeats()
