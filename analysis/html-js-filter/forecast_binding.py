"""Draft a continuation before processing the underscore with the main network."""

import json

import torch

from forecast_draft import cache
from forecast_gate import load
from forecast_rollout import draft_step, predict
from readouts import WORDS, rows, save


def run():
    selected = [r for r in load("forecast-verify.csv") if r["late"] != r["single"] or r["bind"] == "1"]
    buf = cache(max(int(r["t"]) for r in selected) + 12)
    results = []
    for row in selected:
        t, key = int(row["t"]), int(row["key"])
        for label, mask in [("clean", None), ("single", [key]), ("pair", [key, key + 1])]:
            h = rows("model.layers.39.output", [t])
            past = []
            known = [696]
            seq = []
            pr = []
            for j in range(8):
                h, out, _, _, _ = draft_step(
                    h, torch.tensor([t + j]), known, buf, past, block=mask if j == 0 else None
                )
                p = predict(out)[0].softmax(0)
                known = [int(p.argmax())]
                seq.append(WORDS[known[0]])
                pr.append(round(float(p.max()), 5))
            assert seq[0] == row["late" if label == "clean" else label]
            results.append(
                dict(
                    t=t,
                    line=row["line"],
                    bind=row["bind"],
                    case=label,
                    draft="_" + "".join(seq),
                    confidence=json.dumps(pr),
                )
            )
    save("forecast-binding.csv", results)


if __name__ == "__main__":
    run()
