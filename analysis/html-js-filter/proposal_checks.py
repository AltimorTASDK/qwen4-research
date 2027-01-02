"""Archive validation and context-level summaries for the A interference study."""

from math import isfinite
from statistics import correlation, mean

from proposal_report import group, read, stats, write
from proposal_report import run as aggregate


def repeat():
    rows = []
    for (panel,), rs in group(read("repeat"), "panel").items():
        for mode in ("tail", "first3", "last", "clean2", "strict2"):
            baseline = "strict" if mode == "strict2" else "clean"
            ds = []
            for pair in group(rs, "i").values():
                m = {r["mode"]: float(r["gap"]) for r in pair}
                ds.append(m[mode] - m[baseline])
            rows.append(
                dict(
                    panel=panel,
                    mode=mode,
                    baseline=baseline,
                    n=len(ds),
                    different=sum(v != 0 for v in ds),
                    mae=mean(abs(v) for v in ds),
                    maximum=max(abs(v) for v in ds),
                )
            )
    write("repeat-summary", rows)


def url():
    rows = []
    for (panel,), rs in group(read("url"), "panel").items():
        maps = [{r["variant"]: float(r["gap"]) for r in ts} for ts in group(rs, "f").values()]
        for v in maps[0]:
            d = [m[v] - m["narrow"] for m in maps]
            rows.append(
                dict(
                    panel=panel,
                    variant=v,
                    **stats(d),
                    narrow=mean(m["narrow"] for m in maps),
                    value=mean(m[v] for m in maps),
                )
            )
    write("url-summary", rows)


def restores():
    nulls = read("null")
    chain = {(r["i"], r["donor"]): float(r["gap"]) for r in read("chain") if r["run"] == "all_out"}
    rows = []
    base = read("url")
    assert len(chain) == 32 and len(nulls) == 288
    for (run,), ts in group(nulls, "run").items():
        assert len(ts) == len(chain)
        delta = []
        for r in ts:
            assert r["ref"] == base[int(r["i"])]["gap"]
            d = float(r["gap"]) - float(r["ref"])
            if run == "restore_target":
                assert float(r["gap"]) == chain[r["i"], r["donor"]]
            elif run != "restore_tail":
                assert d == 0
            delta.append(abs(d))
        rows.append(
            dict(
                run=run,
                n=len(delta),
                different=sum(v != 0 for v in delta),
                mae=mean(delta),
                maximum=max(delta),
            )
        )
    write("null-summary", rows)


def attention():
    data = read("reads")
    assert len(data) == 1536
    rows = []
    for (layer, h, v), ts in group(data, "layer", "head", "variant").items():
        for split, bound in [("discovery", 0), ("confirmation", 1)]:
            rs = [r for r in ts if int(r["f"]) // 4 == bound]
            assert len(rs) == 4
            metrics = {
                k: mean(float(r[k]) for r in rs)
                for k in rs[0]
                if k not in ["i", "f", "variant", "layer", "head", "max_row"]
            }
            rows.append(dict(split=split, layer=layer, head=h, variant=v, **metrics))
    write("reads-summary", rows)


def interactions():
    # All 16 combinations must share references with the earlier one-path runs.
    base = read("url")
    chain = {(r["i"], r["donor"], r["run"]): r["gap"] for r in read("chain")}
    exit_test = {(r["i"], r["donor"], r["run"]): r["gap"] for r in read("confirm")}
    values = {}
    for (i, d), ts in group(read("joint"), "i", "donor").items():
        assert len(ts) == 16
        recipient = base[int(i)]
        donor = base[int(d)]
        side = int(ts[0]["side"])
        variant = (donor, recipient)[side]["variant"]
        assert (recipient, donor)[side]["variant"] == "narrow"
        scores = {r["run"]: r["gap"] for r in ts}
        for name, run in [
            ("free", "noun"),
            ("gdn", "linear_pre"),
            ("qsa", "sparse_pre"),
            ("all", "all_pre"),
        ]:
            assert scores["free_" + name] == chain[i, d, run]
        if int(recipient["f"]) >= 4:
            for name, run in [
                ("keep", "noun_keep3,14"),
                ("drop", "noun_drop3,14"),
                ("all", "noun_hold"),
            ]:
                assert scores[name + "_free"] == exit_test[i, d, run]
        values[variant, recipient["f"], side] = {
            key: (1 - 2 * side) * (float(z) - float(recipient["gap"])) for key, z in scores.items()
        }
    assert len(values) == 32
    rows = []
    for variant in ["generic", "other"]:
        for f in range(8):
            lr = [values[variant, str(f), side] for side in (0, 1)]

            def avg(k):
                return mean(t[k] for t in lr)

            free = avg("free_free")
            held = avg("free_gdn")
            drop = avg("drop_free")
            both = avg("drop_gdn")
            rows.append(
                dict(
                    variant=variant,
                    f=f,
                    free=free,
                    gdn_restored=held,
                    heads_restored=drop,
                    both_restored=both,
                    heads_effect=free - drop,
                    heads_after_gdn=held - both,
                    interaction=free - drop - held + both,
                )
            )
    write("interaction", rows)
    write(
        "interaction-summary",
        [
            dict(variant=v, metric=k, **stats([t[k] for t in ls]))
            for (v,), ls in group(rows, "variant").items()
            for k in rows[0]
            if k not in ("variant", "f")
        ],
    )


def replay_comparison():
    """Compare all sixteen live query swaps to the existing per-head steering sweep."""
    import csv
    from pathlib import Path

    path = Path(__file__).with_name("address-headwise.csv")
    with path.open(encoding="utf8", newline="") as fp:
        original = list(csv.DictReader(fp))
    baseline = float(next(r for r in original if r["edit"] == "base")["gap"])
    full = read("exit-summary")
    valid = read("confirm-summary")
    rows = []
    for r in original:
        if r["edit"] == "base":
            continue
        h = int(r["edit"].split(":")[1])
        row = dict(head=h, scale=float(r["scale"]), replay_shift=float(r["gap"]) - baseline)
        for label in ("generic", "other"):
            for subset, group_rows in (("discovery", full), ("confirmation", valid)):
                values = [
                    float(t["gap"]) for t in group_rows if t["b"] == label and t["run"] == f"query{h}"
                ]
                assert len(values) == int(subset == "discovery" or h in (3, 5, 10, 14))
                row[label + "_" + subset] = values[0] if values else ""
        rows.append(row)
    write("replay", rows)
    out = []
    for (scale,), ts in group(rows, "scale").items():
        assert sorted(r["head"] for r in ts) == list(range(16))
        for panel, exclude in [("all", set()), ("other_heads", {3, 5, 14})]:
            sub = [t for t in ts if t["head"] not in exclude]
            x = [t["replay_shift"] for t in sub]
            for label in ("generic", "other"):
                y = [t[label + "_discovery"] for t in sub]
                out.append(
                    dict(scale=scale, panel=panel, variant=label, n=len(sub), pearson=correlation(x, y))
                )
    write("replay-summary", out)


def checks():
    for name, n in [
        ("base", 896),
        ("anchor", 672),
        ("cross", 512),
        ("length", 1376),
        ("screen", 1024),
        ("sanity", 432),
        ("layers", 1032),
        ("contrasts", 1056),
        ("route", 928),
        ("held", 928),
        ("edges", 1440),
        ("lexroutes", 1536),
        ("fine", 848),
        ("mediation", 848),
        ("repeat", 224),
        ("validate", 1472),
        ("url", 320),
        ("lexheads", 544),
        ("extra", 1488),
        ("heads", 512),
        ("urlpaths", 640),
        ("lexvalid", 832),
        ("chain", 1280),
        ("exit", 576),
        ("confirm", 928),
        ("joint", 512),
    ]:
        data = read(name)
        assert len(data) == n, (name, len(data), n)
        assert all(None not in r and None not in r.values() for r in data)
        for r in data:
            assert all(isfinite(float(r[k])) for k in ("gap", "stop", "pre") if k in r)
    base = read("base")
    for r in read("sanity"):
        x = base[int(r["i"])]
        if r["mode"] == "truncate":
            continue
        if r["mode"] in ("pre", "stop"):
            continue
        if r["mode"] in ("target", "all_out", "switch"):
            x = next(
                t
                for t in base
                if t["f"] == x["f"]
                and t["panel"] == x["panel"]
                and t["variant"] != x["variant"]
                and t["variant"] in ("narrow", "generic")
            )
        assert all(float(x[k]) == float(r[k]) for k in ["gap", "stop", "pre"]), r
    assert all(
        float(t["delta"]) == float(t["pre_delta"]) == 0
        for t in read("prefix")
        if t["form"] == "scramble" and t["panel"] != "far"
    )
    lexscores = {
        r["i"]: float(r["lex"])
        for r in read("prefix")
        if r["archive"] == "cross" and r["form"] == "strict"
    }
    for r in read("lexroutes"):
        if r["run"] == "source" and r["source"] == "before":
            assert float(r["match_minus_search"]) == lexscores[r["donor"]], r
    assert all(float(r["avg"]) == 0 for r in read("lexvalid-summary") if r["run"].endswith("_null"))
    url_base = read("url")
    for r in read("urlpaths"):
        if r["run"] == "direct" and r["source"] == "before":
            assert r["gap"] == url_base[int(r["donor"])]["gap"]
    restores()
    attention()
    interactions()
    replay_comparison()
    anchor = {
        (r["i"], r["donor"]): r["gap"]
        for r in read("urlpaths")
        if r["run"] == "recurrent" and r["source"] == "pre"
    }
    for name in ["exit", "confirm"]:
        subset = [r for r in read(name) if r["run"] == "pre"]
        assert len(subset) == 16
        for r in subset:
            assert r["gap"] == anchor[r["i"], r["donor"]]
    assert len(read("lexvalid")) > 0
    assert len(group(read("lexvalid"), "i", "donor")) == 32
    print(
        "Counts, score finiteness, identity and transfer controls, prefix and lexical pair checks passed."
    )


if __name__ == "__main__":
    aggregate()
    repeat()
    url()
    checks()
