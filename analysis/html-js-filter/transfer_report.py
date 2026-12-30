"""Check coverage and keep only measured forecasts and compact scan totals."""

import csv
import json
import math
from itertools import chain
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / ".cache" / "scan-results"


def save(name, records):
    with (HERE / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def run():
    jobs = json.loads((SOURCE / "jobs.json").read_bytes())
    words = json.loads((HERE / ".cache/transfer/vocab.json").read_bytes())
    with (HERE / "transfer-inventory.csv").open(encoding="utf8") as f:
        inventory = {int(r["id"]): r for r in csv.DictReader(f)}
    assert len(jobs) == len(list((SOURCE / "out").glob("*.json")))
    assert all(job["id"] in inventory for job in jobs)
    records = []
    summaries = []
    for i, info in inventory.items():
        count = 0
        rows = []
        tokens = 0
        windows = 0
        full = 0
        for j, job in enumerate(jobs):
            if job["id"] != i:
                continue
            data = json.loads((SOURCE / "out" / f"{j}.json").read_bytes())
            assert data["job"] == job
            count += job["count"]
            windows += 1
            tokens += job["hi"] - job["lo"]
            if job["lo"] == 0:
                full += job["count"]
            assert all(job["first"] <= r["t"] < job["hi"] for r in data["rows"])
            for r in data["rows"]:
                r["names"] = " ".join(r["names"])
                rows.append(dict(task=info["task"], window=j, start=job["lo"], **r))
        if int(info["prefill"]):
            plan = json.loads((HERE / f".cache/transfer/{i}.json").read_bytes())
            expected = [t for t in plan["sites"] if t < plan["prefill"]]
            seen = [
                t for job in jobs if job["id"] == i for t in expected if job["first"] <= t < job["hi"]
            ]
            assert expected == seen and len(seen) == count
            eligible = set(expected)
            assert all(r["t"] in eligible for r in rows)
            ids = np.load(HERE / f".cache/transfer/{i}.npy", mmap_mode="r")
            for r in rows:
                t = r["t"]
                r["recorded_under"] = int(ids[t + 1]) == 696 if t + 1 < len(ids) else ""
                r["recorded_name"] = (
                    words[ids[t + 2]] if r["recorded_under"] and t + 2 < len(ids) else ""
                )
                r["agreement"] = r["early3"].casefold() == r["early4"].casefold()
        assert count == int(info["eligible"]) or info["task"] == "html-js-filter"
        assert len({r["t"] for r in rows}) == len(rows)
        records.extend(rows)
        summaries.append(
            dict(
                task=info["task"],
                ops=info["operators"],
                screened=count,
                full_prefix=full,
                windows=windows,
                prefill=tokens,
                proposed_under=len(rows),
                aligned=sum(r["aligned"] for r in rows),
                agreed=sum(r["aligned"] and r["agreement"] for r in rows),
                conflicts=sum(r["conflict"] for r in rows),
                proposals=sum(bool(r["proposal"]) for r in rows),
                fires=sum(r["bind"] for r in rows),
            )
        )
    assert [r["t"] for r in records if r["task"] == "html-js-filter" and r["bind"]] == [27759]
    save("transfer-results.csv", records)
    save("transfer-summary.csv", summaries)
    save("transfer-windows.csv", [dict(window=j, **job) for j, job in enumerate(jobs)])
    print(
        {
            k: sum(int(r[k]) for r in summaries if r["task"] != "html-js-filter")
            for k in list(summaries[0])[1:]
        }
    )
    print("Triggers", [(r["task"], r["line"], r["late"], r["proposal"]) for r in records if r["bind"]])
    print("Calibration", [r for r in records if r["task"] == "html-js-filter" and r["t"] == 27759])


def probabilities(top):
    p = {k: math.exp(value) for value, k, _ in top}
    return dict(
        winner=top[0][1],
        p_first=math.exp(top[0][0]),
        p_url=p.get(1050, ""),
        p_SC=p.get(3423, ""),
        p_RX=p.get(44287, ""),
        top=json.dumps(top),
    )


def live():
    words = json.loads((HERE / ".cache/transfer/vocab.json").read_bytes())
    rows = []
    for fit, fname in [("pod", "live"), ("local", "local-live"), ("protected", "protected-live")]:
        for line in (SOURCE / (fname + ".jsonl")).read_text().splitlines():
            d = json.loads(line)
            assert d["cached"] == 0 and d["ids"][0] == d["first"][0][1]
            row = dict(
                fit=fit,
                scale=d["scale"],
                t=d["t"],
                variant=d["variant"],
                continuation="".join(words[k] for k in d["ids"]).strip().replace("\n", "\\n"),
                **probabilities(d["first"]),
            )
            rows.append(row)
    for fit in ("pod", "local", "protected"):
        for t in (27760, 27641, 27656, 25826):
            subset = [r for r in rows if (r["fit"], r["variant"], r["t"]) == (fit, "base", t)]
            assert [r["scale"] for r in subset] == [0, 6, 9, 0]
            assert subset[0]["winner"] == subset[-1]["winner"]
    save("address-live.csv", rows)
    for r in rows:
        if r["variant"] == "base" and r["t"] == 27760:
            print(r["fit"], r["scale"], r["continuation"], round(r["p_first"], 4))
    order = []
    for line in chain.from_iterable(
        (SOURCE / fn).read_text().splitlines() for fn in ("order.jsonl", "context.jsonl")
    ):
        d = json.loads(line)
        for r in d["rows"]:
            order.append(
                dict(
                    reverse=d["reverse"],
                    edit=d["label"],
                    steps=r["depth"],
                    aligned=r["aligned"],
                    aux=words[r["aux"]],
                    att_def=r["mass"][0],
                    att_first=r["mass"][1],
                    att_second=r["mass"][2],
                    aux_url=r["probs"][0],
                    aux_cap=r["probs"][1],
                    aux_SC=r["probs"][2],
                    aux_RX=r["probs"][3],
                    **probabilities(r["main"]),
                )
            )
    assert len(order) == len({(r["reverse"], r["edit"], r["steps"]) for r in order}) == 58
    save("address-order.csv", order)


if __name__ == "__main__":
    run()
    live()
