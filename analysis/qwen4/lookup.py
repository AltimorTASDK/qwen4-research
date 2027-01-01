"""Look up Qwen4 measurements without loading model dependencies."""

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAYERS = [str(i) for i in range(40)] + ["mtp"]


def kind(layer):
    if layer == "mtp":
        return "MTP"
    return "QSA" if int(layer) % 4 == 3 else "DeltaNet"


def numbers(s):
    return [int(n) for n in s.split(",")] if s != "-" else []


def heads(row):
    if row["site"] == "V":
        group = int(row["kv"])
        return list(range(group * 8, group * 8 + 8))
    return numbers(row["head"])


def load():
    with (ROOT / "index.tsv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def validate(data):
    seen = set()
    for row in data:
        key = row["id"]

        def check(cond):
            if not cond:
                raise ValueError(f"Invalid entry {key!r} in index.tsv")

        check(
            None not in row and all(row.values()) and key not in seen and re.fullmatch("[a-z0-9-]+", key)
        )
        seen.add(key)
        layer = row["layer"]
        check(layer in LAYERS)
        recurrent = kind(layer) == "DeltaNet"
        check(row["site"] in ("delta", "QK", "V", "gated", "moe", "mlp-in", "out", "mix"))
        check(row["evidence"] in ("lens", "read", "path", "live", "contrast", "edit"))
        check(all(h in range(32 if recurrent else 16) for h in heads(row)))
        check(all(i in range(4) for i in numbers(row["stream"])))
        expert = row["expert"] != "-"
        if expert:
            check(row["site"] == "moe" and row["head"] == "-" and int(row["expert"]) in range(256))
        width = 512 if expert else 128 if recurrent else 256
        check(all(i in range(width) for i in numbers(row["channel"])))
        if row["site"] == "V":
            check(row["head"] == "-" and row["kv"] in ("0", "1") and not recurrent)
        else:
            check(row["kv"] == "-")
        if row["channel"] != "-":
            check(expert or (heads(row) and row["site"] in ("delta", "QK", "V", "gated")))
        if row["site"] == "delta":
            check(recurrent)
        if row["site"] in ("QK", "gated"):
            check(not recurrent)
        for link in row["source"].split(","):
            check((ROOT.parent / link).is_file())
        check(len(row["claim"]) <= 150 and len(row["scope"]) <= 75)


def label(layer):
    return "MTP" if layer == "mtp" else "L" + layer


def describe(row, detail=False):
    loc = [label(row["layer"]), row["site"]]
    for k, short in [("head", "H"), ("kv", "KV"), ("expert", "E"), ("channel", "C"), ("stream", "S")]:
        if row[k] != "-":
            loc.append(short + row[k])
    print(f"{' '.join(loc)}  {row['id']}  [{row['evidence']}]  {row['claim']}")
    if detail:
        print(
            "  "
            + row["scope"]
            + "  |  "
            + "  ".join("analysis/" + link for link in row["source"].split(","))
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--layer", type=str.lower, choices=LAYERS)
    for field in ["head", "kv", "expert", "channel", "stream"]:
        p.add_argument("--" + field, type=int)
    p.add_argument("--feature", help="Stable entry ID")
    p.add_argument("--find", help="Case-insensitive text fragment")
    p.add_argument("--detail", action="store_true")
    args = p.parse_args()
    data = load()
    validate(data)
    if args.check:
        print(f"Validated {len(data)} entries and all local evidence links.")
        return
    filters = [v for k, v in vars(args).items() if k not in ("check", "detail")]
    if not args.detail and all(v is None for v in filters):
        for layer in LAYERS:
            names = [r["id"] for r in data if r["layer"] == layer]
            if names:
                prefix = label(layer) if layer == "mtp" else f"{label(layer)} {kind(layer)}"
                print(prefix, " ".join(names))
        return
    found = 0
    for r in data:
        if args.layer and r["layer"] != args.layer:
            continue
        if args.head is not None and args.head not in heads(r):
            continue
        if args.expert is not None and args.expert not in numbers(r["expert"]):
            continue
        if args.kv is not None and not (
            kind(r["layer"]) != "DeltaNet" and any(h // 8 == args.kv for h in heads(r))
        ):
            continue
        if args.stream is not None and args.stream not in numbers(r["stream"]):
            continue
        if args.channel is not None and args.channel not in numbers(r["channel"]):
            continue
        if args.feature and r["id"] != args.feature:
            continue
        if args.find and args.find.casefold() not in " ".join(r.values()).casefold():
            continue
        describe(r, args.detail or args.feature)
        found += 1
    if not found:
        print("No mapped features for this selection.")


if __name__ == "__main__":
    main()
