"""Can a second MTP pass at the operator recover the competing name?

Compare masking prior matches blindly with requiring an aligned conflict and
a unique definition. The candidate underscore always comes from the main head.
"""

import torch

from forecast_draft import cache
from forecast_gate import load
from forecast_rollout import draft_step, predict
from readouts import TRACE, WORDS, rows, save


def run():
    proposals = load("forecast-proposals.csv")
    ts = [int(r["t"]) for r in proposals]
    buf = cache(max(ts) + 12)
    results = []
    for t, row in zip(ts, proposals):
        h = rows("model.layers.39.output", [t])

        def forward(block):
            state, out, _, keys, p = draft_step(h, torch.tensor([t]), [696], buf, [], block=block)
            s = predict(out)[0]
            return int(s.argmax()), float(s.softmax(0).max()), keys[0], p[0].mean(0)

        base, p0, keys, mass = forward(None)
        # For a previously written operator + underscore + name, the
        # auxiliary K/V at the underscore already contains the name embedding.
        ids = TRACE.ids
        matches = [
            k
            for k in keys.tolist()
            if 1 <= k < t and ids[k - 1] == ids[t] and ids[k] == 696 and ids[k + 1] == base
        ]
        key = max(matches, key=lambda j: float(mass[keys == j].sum())) if matches else -1
        if matches:
            single, p1, _, _ = forward([key])
            pair, p2, _, _ = forward([key, key + 1])
            allpairs, p3, _, _ = forward(sorted({i for j in matches for i in (j, j + 1)}))
        else:
            single = pair = allpairs = base
            p1 = p2 = p3 = p0
        # Preserve the case from the earlier declaration. The earlier drafts
        # and both mask sizes must support the same name prefix.
        bind = bool(
            row["proposal"]
            and matches
            and WORDS[base] == row["late"]
            and single == pair
            and WORDS[single].casefold() == row["early3"].casefold()
            and row["proposal"].startswith("_" + WORDS[single])
        )
        results.append(
            dict(
                t=t,
                line=row["line"],
                operator=row["operator"],
                late=WORDS[base],
                p=p0,
                key=key,
                mass=float(mass[keys == key].sum()),
                matched=len(matches),
                single=WORDS[single],
                p_single=p1,
                pair=WORDS[pair],
                p_pair=p2,
                all_pairs=WORDS[allpairs],
                p_all=p3,
                proposal=row["proposal"],
                bind=int(bind),
                choice=WORDS[single if bind else base],
            )
        )
    save("forecast-verify.csv", results)
    print(len(results), "tested", sum(bool(r["matched"]) for r in results), "matched")
    for col in ["single", "pair", "all_pairs", "choice"]:
        changes = [(r["line"], r["late"], r[col]) for r in results if r[col] != r["late"]]
        print(col, len(changes), changes[:15])
    print([r for r in results if r["bind"]])


if __name__ == "__main__":
    run()
