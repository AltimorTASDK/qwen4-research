"""A pre-underscore conflict detector using only predictions and prefix text."""

import json
import re
from collections import defaultdict

from forecast_gate import load
from readouts import TRACE, WORDS, lineno, save

DECL = re.compile(rb"\bdef +(_[A-Za-z][A-Za-z_0-9]*)\s*\(")


def prefix_choice(raw, early, late):
    """Return a conflicting forecast prefix and all matching prior declarations.

    raw ends immediately AFTER the operator, before any space-underscore.
    early contains the two draft token lists from the earlier positions.
    The caller has checked that the backbone predicts space-underscore.
    """
    if any(len(tokens) < 2 or tokens[-2] != " _" for tokens in early):
        return None
    # The caller also verifies the preceding intermediate tokens.
    a, b = [tokens[-1].casefold() for tokens in early]
    if not a or a != b or a == late.casefold():
        return None
    names = sorted(
        {m[1].decode() for m in DECL.finditer(raw) if m[1].decode().casefold().startswith("_" + a)}
    )
    return a, names


def run():
    drafts = defaultdict(dict)
    for source in ("forecast-mtp.csv", "forecast-holdout.csv", "forecast-extra.csv"):
        for row in load(source):
            drafts[int(row["token"])][int(row["steps"])] = row
    scan = load("forecast-scan.csv")
    records = []
    ids = TRACE.ids
    for row in scan:
        if row["proposes_under"] != "1":
            continue
        t = int(row["t"]) + 1
        one, two, three, four = [drafts[t][i] for i in range(1, 5)]
        early = [json.loads(r["draft"]) for r in [three, four]]
        # Check the proposed syntax through the still-hypothetical underscore.
        # The last token (identifier) is not included in the prefix comparison.
        aligned = all(
            seq[:-1] == [WORDS[i] for i in ids[t - len(seq) + 2 : t]] + [" _"] for seq in early
        )
        assert aligned == (three["branch_correct"] == "1" and four["branch_correct"] == "1")
        result = prefix_choice(TRACE.text[: TRACE.offsets[t]], early, one["best"]) if aligned else None
        names = [] if result is None else result[1]
        matches = []
        if result and one["best"].isidentifier():
            matches = [
                j
                for j in range(2, t)
                if ids[j - 1] == 696 and ids[j - 2] == ids[t - 1] and WORDS[ids[j]] == one["best"]
            ]
        # No requirement that a match or the earlier function be recent.
        trigger = len(names) == 1 and bool(matches)
        records.append(
            dict(
                t=t - 1,
                line=lineno(t - 1),
                operator=row["operator"],
                p_under=row["p_under"],
                early3=early[0][-1],
                early4=early[1][-1],
                late=one["best"],
                aligned=int(aligned),
                conflict=int(result is not None),
                names=" ".join(names),
                copy_keys=" ".join(map(str, matches)),
                proposal=names[0] if trigger else "",
            )
        )
    save("forecast-proposals.csv", records)
    for r in records:
        if r["conflict"]:
            print(r)


if __name__ == "__main__":
    run()
