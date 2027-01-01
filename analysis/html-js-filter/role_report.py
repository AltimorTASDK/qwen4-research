"""Aggregate measurements from behavior, source binding and activation transfers."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / f"role-{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, items):
    with (ROOT / f"role-{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def group(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def win(r):
    return next(
        (s for s in ["helper", "first", "second", "either", "both"] if r["winner"] == r.get(s)), "other"
    )


def metric(r, k):
    return float(r[k])


def bias(r):
    return metric(r, "a") - metric(r, "b")


def wrap(r):
    return metric(r, "h") - metric(r, "a")


def expect(r):
    if r["cue"] in ("first", "second"):
        return r["cue"]
    if r["cue"] in ("prefix", "suffix", "starts", "ends", "alpha", "omega"):
        return "second" if (r["role"] == "1") ^ (r["cue"] in ("suffix", "ends", "omega")) else "first"
    return None


def behavior(base):
    records = []
    for (where, cue), rs in group(
        [r for r in base if r["shape"] == "000" and int(r["family"]) < 4], "where", "cue"
    ).items():
        assert len(rs) == 32
        aligned = [bias(r) * (1 if expect(r) == "first" else -1) for r in rs if expect(r)]
        counts = Counter(map(win, rs))
        records.append(
            dict(
                where=where,
                cue=cue,
                n=len(rs),
                **{c: counts[c] for c in ["helper", "first", "second", "other"]},
                correct=sum(win(r) == expect(r) for r in rs) if aligned else "",
                gap=mean(map(bias, rs)),
                directed=mean(aligned) if aligned else "",
                self_gap=mean(map(wrap, rs)),
                p_helper=mean(float(r["ph"]) for r in rs),
            )
        )
    write("behavior", records)
    panel = [r for r in base if int(r["family"]) < 4 and r["cue"] == "none"]
    syntax = []
    for (shape,), rs in group(panel, "shape").items():
        counts = Counter(map(win, rs))
        syntax.append(
            dict(
                shape=shape,
                n=len(rs),
                **{c: counts[c] for c in ["helper", "first", "second", "other"]},
                gap=mean(map(bias, rs)),
                self_gap=mean(map(wrap, rs)),
            )
        )
    write("syntax", syntax)
    diffs = []
    for meta, rs in group(panel, "family", "flip", "order", "role").items():
        g = {r["shape"]: bias(r) for r in rs}
        for other in ("0", "2"):
            # gap = logit(first) - logit(second). Positive favors syntactically matched source.
            bare = (g[other + "10"] - g["1" + other + "0"]) / 2
            paren = (g["1" + other + "1"] - g[other + "11"]) / 2
            diffs.append(
                dict(
                    zip(("family", "flip", "order", "role"), meta),
                    control=other,
                    bare=bare,
                    paren=paren,
                    alignment=(bare + paren) / 2,
                )
            )
    write("syntax-pairs", diffs)
    effects = []
    for meta, rs in group(
        [r for r in base if r["shape"] == "000" and int(r["family"]) < 4],
        "family",
        "flip",
        "order",
        "where",
    ).items():
        table = {(r["role"], r["cue"]): r for r in rs}
        for k, lo, hi in [
            ("operation", "prefix", "suffix"),
            ("paraphrase", "starts", "ends"),
            ("literal", "alpha", "omega"),
        ]:
            if ("0", lo) not in table:
                continue

            def direction(role):
                return (bias(table[role, lo]) - bias(table[role, hi])) / 2

            effects.append(
                dict(
                    zip(("family", "flip", "order", "where"), meta),
                    contrast=k,
                    prefix_first=direction("0"),
                    prefix_second=direction("1"),
                    interaction=(direction("0") - direction("1")) / 2,
                )
            )
    write("binding", effects)


def factored():
    factor = read("factor")
    assert len(factor) == 384
    records = []
    for (cue,), rs in group(factor, "cue").items():
        counts = Counter(map(win, rs))
        records.append(
            dict(
                cue=cue,
                n=len(rs),
                **{c: counts[c] for c in ["helper", "first", "second", "either", "both", "other"]},
                or_minus_and=mean(float(r["z_either"]) - float(r["z_both"]) for r in rs),
            )
        )
    write("factored", records)


def patches(base, names):
    items = []
    byid = {int(x["id"]): x for x in base}
    for name in names:
        patch = read(name)
        for keys, rs in group(patch, "group", "mode", "lo", "hi", "start", "end", "heads").items():
            tagged = keys[0].split("_")[0]
            measure = wrap if tagged in ("wrap", "explicit", "remote") else lambda r: -bias(r)
            clean = [byid[int(r["id"])] for r in rs]
            donors = [byid[int(r["donor"])] for r in rs]
            gap = mean(measure(y) - measure(x) for x, y in zip(clean, donors))
            diff = [measure(r) - measure(x) for r, x in zip(rs, clean)]
            items.append(
                dict(
                    file=name,
                    group=keys[0],
                    mode=keys[1],
                    lo=keys[2],
                    hi=keys[3],
                    left=keys[4],
                    right=keys[5],
                    heads=keys[6],
                    n=len(rs),
                    signal=gap,
                    shift=mean(diff),
                    fraction=mean(diff) / gap if abs(gap) > 0.05 else "",
                    positive=sum(t > 0 for t in diff),
                    flips=sum(x["winner"] != r["winner"] for x, r in zip(clean, rs)),
                    agree=sum(y["winner"] == r["winner"] for y, r in zip(donors, rs)),
                )
            )
    write("effects", items)


def vectors(base):
    items = []
    for (axis, component, scale, cue), rs in group(
        [dict(r, cue=base[int(r["id"])]["cue"]) for r in read("vectors")],
        "axis",
        "component",
        "scale",
        "cue",
    ).items():
        measure = wrap if axis in ("explicit", "wrap") else lambda r: -bias(r)
        clean = [base[int(r["id"])] for r in rs]
        assert len(clean) == 16 and min(int(r["family"]) for r in clean) >= 2
        diff = [measure(r) - measure(x) for r, x in zip(rs, clean)]
        target = "helper" if axis in ("explicit", "wrap") else "second"
        items.append(
            dict(
                axis=axis,
                component=component,
                scale=scale,
                cue=cue,
                n=len(rs),
                shift=mean(diff),
                positive=sum(t > 0 for t in diff),
                negative=sum(t < 0 for t in diff),
                initial=sum(x["winner"] == x[target] for x in clean),
                final=sum(r["winner"] == x[target] for r, x in zip(rs, clean)),
            )
        )
    write("vector-summary", items)


def crossover(base):
    rows = []
    for file in ("bridge", "distance", "stage"):
        if not (ROOT / f"role-{file}.csv").exists():
            continue
        fields = ["group", "change", "mode", "lo", "hi", "heads"]
        for key, pairs in group(read(file), *fields).items():
            effects = []
            direct = []
            for (i,), pair in group(pairs, "id").items():
                a, b = sorted(pair, key=lambda r: r["side"])
                assert a["side"] == "0" and b["side"] == "1"
                if file == "distance":
                    direct.append(float(b["direct"]) - float(a["direct"]))
                else:
                    direct.append(bias(base[int(a["donor"])]) - bias(base[int(b["donor"])]))
                effects.append(bias(a) - bias(b))
            assert len(effects) == 8
            rows.append(
                dict(
                    zip(fields, key),
                    n=len(effects),
                    direct=mean(direct),
                    shift=mean(effects),
                    positive=sum(x > 0 for x in effects),
                    negative=sum(x < 0 for x in effects),
                )
            )
    if rows:
        write("crossover", rows)


def neurons(base):
    data = []
    for r in read("units"):
        ref = base[int(r["id"])]
        if int(ref["family"]) < 2:
            continue
        for j in range(3):
            if not r[f"unit{j}"]:
                continue
            data.append(
                dict(
                    **{k: ref[k] for k in ("family", "flip", "order", "role", "cue", "where")},
                    step=r["step"],
                    expert=r["expert"],
                    unit=r[f"unit{j}"],
                    act=float(r[f"act{j}"]),
                    route=float(r["route"]),
                    inj=float(r["inj"]),
                )
            )
    rows = []
    fields = ["step", "expert", "unit", "where"]
    for key, rs in group(data, *fields).items():
        pairs = group(rs, "family", "flip", "order", "role")

        def amp(r):
            return r["act"] * r["route"] * r["inj"]

        for (cue,), ts in group(rs, "cue").items():
            changes = []
            raw = []
            routes = []
            for ps in pairs.values():
                m = {r["cue"]: r for r in ps}
                r = m[cue]
                first = m["first"]
                changes.append(amp(r) - amp(first))
                raw.append(r["act"] - first["act"])
                routes.append(r["route"] - first["route"])
            assert len(changes) == len(ts) == 16
            rows.append(
                dict(
                    zip(fields, key),
                    cue=cue,
                    n=len(ts),
                    raw=mean(raw),
                    routing=mean(routes),
                    amp=mean(map(amp, ts)),
                    shift=mean(changes),
                    negative=sum(v < 0 for v in changes),
                    positive=sum(v > 0 for v in changes),
                )
            )
    write("unit-summary", rows)


def run():
    base = read("base")
    assert len(base) == 1312
    behavior(base)
    crossover(base)
    if (ROOT / "role-units.csv").exists():
        neurons(base)
    if (ROOT / "role-vectors.csv").exists():
        vectors(base)
    if (ROOT / "role-factor.csv").exists():
        factored()
    names = [x for x in ("discovery", "mapped", "heads", "verify") if (ROOT / f"role-{x}.csv").exists()]
    if names:
        patches(base, names)


if __name__ == "__main__":
    run()
