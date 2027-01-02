"""Compute signed contrasts. Unit of aggregation is a naming family."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with open(ROOT / f"proposal-{name}.csv", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with open(ROOT / f"proposal-{name}.csv", "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def group(rows, *keys):
    res = defaultdict(list)
    for r in rows:
        res[tuple(r[k] for k in keys)].append(r)
    return res


def stats(values):
    return dict(
        n=len(values),
        avg=mean(values),
        pos=sum(t > 0 for t in values),
        neg=sum(t < 0 for t in values),
        lo=min(values),
        hi=max(values),
    )


def behavior(name):
    rows = read(name)
    means = []
    effects = []
    for (panel,), subset in group(rows, "panel").items():
        maps = [{r["variant"]: r for r in rs} for rs in group(subset, "f").values()]
        assert len(maps) == 8
        for v in maps[0]:
            values = [m[v] for m in maps]
            means.append(
                dict(
                    file=name,
                    panel=panel,
                    variant=v,
                    **{
                        k: mean(float(r[k]) for r in values)
                        for k in ["gap", "pre", "stop", "ph", "pr", "pu", "ps", "pc"]
                    },
                )
            )
        # Positive indicates that the second wording increases the margin over the first.
        for one, two in [("narrow", v) for v in maps[0] if v != "narrow"] + [
            ("pattern", "has_pattern"),
            ("has", "has_pattern"),
            ("comma", "generic"),
            ("and_generic", "generic"),
            ("plain", "generic"),
            ("comma_plain", "generic"),
            ("first", "generic"),
            ("full", "generic"),
            ("other", "generic"),
            ("pattern", "generic"),
            ("has", "generic"),
            ("neutral", "generic"),
        ]:
            if one not in maps[0] or two not in maps[0]:
                continue
            for k in ("gap", "stop", "pre"):
                vals = [float(m[two][k]) - float(m[one][k]) for m in maps]
                effects.append(dict(file=name, panel=panel, a=one, b=two, key=k, **stats(vals)))
    return means, effects


def cross():
    data = read("cross")
    results = []
    differences = []
    for (reverse,), rs in group(data, "reverse").items():
        pairs = group(rs, "f", "swapped")
        for op in ["starts", "ends", "has", "includes"]:
            for metric in ("match_minus_search", "match_gap", "search_gap", "stop"):
                for role, base in [
                    ("match", "search"),
                    ("absent", "generic"),
                    ("match", "generic"),
                    ("search", "generic"),
                ]:
                    diffs = defaultdict(list)
                    for (f, sw), ts in pairs.items():
                        m = {t["variant"]: float(t[metric]) for t in ts}
                        d = m[op + "_" + role] - m[op + "_search" if base == "search" else base]
                        diffs[f].append(d)
                    values = [mean(v) for v in diffs.values()]
                    results.append(
                        dict(reverse=reverse, op=op, role=role, base=base, key=metric, **stats(values))
                    )
        for op1, op0 in [("starts", "has"), ("starts", "ends"), ("starts", "includes")]:
            for role in ["match", "search", "absent", "interaction"]:
                diffs = defaultdict(list)
                for (f, sw), ts in pairs.items():
                    m = {t["variant"]: float(t["match_minus_search"]) for t in ts}

                    def shift(op):
                        if role == "interaction":
                            return m[op + "_match"] - m[op + "_search"]
                        return m[op + "_" + role]

                    diffs[f].append(shift(op1) - shift(op0))
                differences.append(
                    dict(
                        reverse=reverse,
                        op1=op1,
                        op0=op0,
                        role=role,
                        **stats([mean(v) for v in diffs.values()]),
                    )
                )
    write("lexical", results)
    write("verbs", differences)


def strict_tables():
    data = {x: read(x) for x in ("cross", "anchor", "base")}
    rows = []
    for r in read("length"):
        orig = data[r["archive"]][int(r["i"])]
        lex = orig.get("match_minus_search", "")
        rows.append(
            dict(
                **r,
                panel=orig.get("panel", "cross"),
                f=orig["f"],
                variant=orig["variant"],
                swapped=orig.get("swapped", ""),
                reverse=orig.get("reverse", ""),
                delta=float(r["gap"]) - float(orig["gap"]),
                pre_delta=float(r["pre"]) - float(orig["pre"]),
                lex_delta=float(r["lex"]) - float(lex) if lex else "",
                changed=int(float(orig["next_name"]) != float(r["win"])),
            )
        )
    write("prefix", rows)
    summary = []
    for (panel, form), rs in group(rows, "panel", "form").items():
        summary.append(
            dict(
                panel=panel,
                form=form,
                n=len(rs),
                mae=mean(abs(r["delta"]) for r in rs),
                largest=max(abs(r["delta"]) for r in rs),
                changed=sum(r["changed"] for r in rs),
            )
        )
    write("length-summary", summary)
    subset = [r for r in rows if r["form"] == "strict"]
    out = []
    for (panel,), rs in group(subset, "panel").items():
        if panel == "cross":
            for rv in ("0", "1"):
                groups = group([r for r in rs if r["reverse"] == rv], "f", "swapped")
                for op in ["starts", "has", "ends"]:
                    by_f = defaultdict(list)
                    for (f, sw), items in groups.items():
                        by_v = {r["variant"]: float(r["lex"]) for r in items}
                        by_f[f].append(by_v[op + "_match"] - by_v[op + "_search"])
                    out.append(
                        dict(
                            panel=panel,
                            variant=op,
                            reverse=rv,
                            **stats([mean(v) for v in by_f.values()]),
                        )
                    )
        else:
            groups = group(rs, "f")
            for (v,) in group(rs, "variant"):
                diff = []
                for items in groups.values():
                    by_v = {r["variant"]: float(r["gap"]) for r in items}
                    diff.append(by_v[v] - by_v["narrow"])
                out.append(dict(panel=panel, variant=v, reverse="", **stats(diff)))
    write("prefix-effects", out)
    return {(r["archive"], r["i"]): r for r in subset}


def lexroutes(name, prefix):
    rows = read(name)
    for r in rows:
        x = prefix["cross", r["i"]]
        y = prefix["cross", r["donor"]]
        sign = 2 * int(r["side"]) - 1
        r.update(
            f=x["f"],
            reverse=x["reverse"],
            shift=sign * (float(r["match_minus_search"]) - float(x["lex"])),
            ref=sign * (float(y["lex"]) - float(x["lex"])),
        )
    out = []
    cols = ["run", "source", "mode", "lo", "hi", "heads"]
    for key, ts in group(rows, *cols).items():
        vals = [mean(r["shift"] for r in rs) for rs in group(ts, "f").values()]
        out.append(
            dict(
                zip(cols, key),
                n=len(vals),
                avg=mean(vals),
                pos=sum(x > 0 for x in vals),
                signal=mean(r["ref"] for r in ts),
                order0=mean(r["shift"] for r in ts if r["reverse"] == "0"),
                order1=mean(r["shift"] for r in ts if r["reverse"] == "1"),
            )
        )
    write(name + "-summary", out)


def patches(file, archive, prefix=None):
    base = read(archive)
    data = []
    if prefix:
        base = [
            dict(r, **{k: prefix[archive, str(i)][k] for k in ("gap", "pre")}, stop="0")
            if (archive, str(i)) in prefix
            else r
            for i, r in enumerate(base)
        ]
    for r in read(file):
        if prefix:
            assert (archive, r["i"]) in prefix and (archive, r["donor"]) in prefix
            r["stop"] = "0"
        if r["run"] == "via_pre":
            if r["source"] == r["clamp"]:
                r["source"] = "earlier"
            r["clamp"] = "earlier"
        if file in ("route", "held") and r["run"].startswith(("left", "right", "emit", "read", "spill")):
            r["source"] = r["run"]
        if r["run"] == "block" and "-" in r["source"]:
            r["source"] = "A+6"
        if r["run"] == "except_pre":
            r["source"] = "earlier"
        if r["run"] == "except_A":
            r["source"] = "after_A"
        a = base[int(r["i"])]
        b = base[int(r["donor"])]
        assert a["panel"] == b["panel"] and a["f"] == b["f"]
        side = int(r["side"])
        r.update(panel=a["panel"], f=a["f"], a=(a, b)[side]["variant"], b=(b, a)[side]["variant"])
        for k in ("gap", "stop", "pre"):
            if file in ("urlpaths", "chain", "exit", "confirm", "joint") and k == "stop":
                a[k] = b[k] = r[k] = 0
            r["d_" + k] = (1 - 2 * side) * (float(r[k]) - float(a[k]))
            r["ref_" + k] = (1 - 2 * side) * (float(b[k]) - float(a[k]))
        data.append(r)
    cols = ["panel", "a", "b", "run", "clamp", "source", "mode", "lo", "hi", "count", "heads"]
    results = []
    for meta, rs in group(data, *cols).items():
        families = group(rs, "f")
        row = dict(zip(cols, meta), n=len(families))
        for k in ("gap", "stop", "pre"):
            ref = mean(t["ref_" + k] for t in rs)
            diff = [mean(t["d_" + k] for t in fam) for fam in families.values()]
            row[k] = mean(diff)
            row[k + "_ref"] = ref
            target = [mean(t["ref_" + k] for t in fam) for fam in families.values()]
            den = sum(x * x for x in target)
            row[k + "_slope"] = sum(x * y for x, y in zip(target, diff)) / den if den else ""
            row[k + "_mae"] = mean(abs(x - y) for x, y in zip(target, diff))
            row[k + "_sign"] = sum(x * y > 0 for x, y in zip(target, diff))
            row[k + "_pos"] = sum(t > 0 for t in diff)
            row[k + "_neg"] = sum(t < 0 for t in diff)
            for side in ("0", "1"):
                v = [t["d_" + k] for t in rs if t["side"] == side]
                row[k + "_" + side] = mean(v) if v else ""
        results.append(row)
    if prefix or file in ("urlpaths", "chain", "exit", "confirm", "joint"):
        results = [{k: v for k, v in r.items() if not k.startswith("stop")} for r in results]
    write(file + "-summary", results)


def run():
    def exists(n):
        return (ROOT / f"proposal-{n}.csv").exists()

    means = []
    effects = []
    for name in ["base", "anchor"]:
        if exists(name):
            m, d = behavior(name)
            means += m
            effects += d
    if means:
        write("means", means)
        write("effects", effects)
    if exists("cross"):
        cross()
    prefix = strict_tables() if exists("length") else None
    for n in ["lexroutes", "lexheads", "lexvalid"]:
        if exists(n):
            lexroutes(n, prefix)
    for file in ("urlpaths", "chain", "exit", "confirm", "joint"):
        if exists(file):
            patches(file, "url")
    for name in [
        "screen",
        "layers",
        "contrasts",
        "route",
        "heads",
        "validate",
        "held",
        "fine",
        "mediation",
        "extra",
    ]:
        if exists(name):
            patches(
                name,
                "anchor" if name in ("held", "fine", "heads", "validate", "extra") else "base",
                prefix if name in ("fine", "mediation", "heads", "validate", "extra") else None,
            )


if __name__ == "__main__":
    run()
