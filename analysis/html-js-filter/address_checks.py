"""Validate the offline tables. Optional --replay feeds saved activations to the scan."""

import csv
import sys
from pathlib import Path


def table(n):
    with open("address-" + n + ".csv", encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    assert data and not any(
        None in r or any(x in ["nan", "inf", "-inf"] for x in r.values()) for r in data
    )
    return data


def checks():
    baseline = {r["edit"]: r for r in table("edits") if r["steps"] == "1"}
    assert abs(float(baseline["base"]["p_SC"]) - float(baseline["rebuild"]["p_SC"])) < 0.005
    assert float(baseline["swap_state"]["p_url"]) > 0.98
    assert abs(float(baseline["base"]["p_SC"]) - float(baseline["swap_pos"]["p_SC"])) < 0.01
    assert len(table("heads")) == 16 * 3 * 4
    split = table("split")
    assert len(split) == 55
    assert all(abs(float(r["m_url"]) + float(r["m_SC"]) - 0.334618) < 1e-5 for r in split)
    assert all(r["best"] == "SC" for r in split if r["heads"] == "all")
    assert len(table("precision")) == 15
    assert len(table("backbone")) == 2560
    assert len(table("origin")) == 80
    for other in ["27612", "27656"]:
        d = [r for r in table("origin") if r["donor"] == other]
        assert abs(sum(float(r["sum"]) for r in d) - (float(d[0]["base"]) - float(d[0]["alt"]))) < 0.003
    assert min(float(r["cos"]) for r in table("writes")) > 0.9999
    assert len(table("controls")) == 344 * 6
    assert all(
        r["unchanged"] == "1"
        for r in table("controls")
        if r["edit"] == "contrast" and r["group"] == "under" and r["t"] != "27759"
    )
    for name in ("history", "streams", "weights", "patch", "main", "last", "headwise", "group"):
        table(name)
    assert any(r["best"] == "url" for r in table("group"))
    print("Local intervention checks passed")


def measurements():
    """Check the saved live and transfer results without the model or private inputs."""
    order = table("order")
    assert len(order) == 58
    assert all(
        float(r["att_first"]) > float(r["att_second"]) and r["aux"] == "SC"
        for r in order
        if r["steps"] == "1"
    )
    assert all(r["aligned"] == "True" and r["aux"].lower() == "url" for r in order if r["steps"] == "3")
    live = table("live")
    assert len(live) == 81
    for r in live:
        if r["t"] == "27760" and not r["variant"].startswith("other-"):
            target = "SCHEME_RE.match(tail)" if r["scale"] == "0" else "url_dangerous(tail)"
            assert r["continuation"].startswith(target)
        if r["t"] == "27656" and r["fit"] == "protected":
            assert r["continuation"].startswith("SCHEME_ANYWHERE_RE.search(flat)")
    others = [r for r in live if r["variant"].startswith("other-")]
    assert len(others) == 16 and len({(r["variant"], r["winner"]) for r in others}) == 8
    with open("transfer-summary.csv", encoding="utf8") as f:
        other = [r for r in csv.DictReader(f) if r["task"] != "html-js-filter"]
    assert len(other) == 66
    for col, expected in {
        "windows": 97,
        "screened": 84104,
        "proposed_under": 408,
        "aligned": 226,
        "agreed": 219,
        "conflicts": 0,
        "fires": 0,
    }.items():
        assert sum(int(r[col]) for r in other) == expected
    with open("transfer-results.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["task"], r["line"]) for r in rows if r["bind"] == "True"] == [("html-js-filter", "1511")]
    print("Live and cross-transcript measurement checks passed")


def replay():
    # CPU equivalent of the worker on the calibration prefix only.
    import json
    import os

    import torch

    import forecast_draft
    import transfer_test
    from forecast_rollout import HEAD, draft_step
    from readouts import TRACE
    from revision_queries import mix
    from transfer_prefill import jobs

    os.chdir(".cache")
    first = next(jobs())
    assert first["id"] == 23
    path = Path("calibration.bin")
    try:
        with path.open("wb") as f:
            for start in range(0, first["hi"], 2048):
                z = TRACE.read_site("model.layers.39.output", start, min(start + 2048, first["hi"]))[0]
                f.write(z.view(torch.int16).numpy().tobytes())
        forecast_draft.main_mix = mix
        forecast_draft.draft_step = draft_step
        forecast_draft.HEAD = HEAD
        transfer_test.m = forecast_draft
        transfer_test.words = json.loads(Path("transfer/vocab.json").read_bytes())
        rows = transfer_test.score(first, path)
        print(rows)
        assert [r["t"] for r in rows if r["bind"]] == [27759]
    finally:
        import gc

        gc.collect()
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    checks()
    if "--measurements" in sys.argv:
        measurements()
    if "--replay" in sys.argv:
        replay()
