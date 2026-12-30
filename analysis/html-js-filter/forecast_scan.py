"""Scan before the underscore, including operator positions without one in the text."""

import json

from forecast_draft import cache
from forecast_rollout import predict, run_paths
from readouts import ROOT, TRACE, WORDS, rows, save


def run():
    msgs = json.loads(
        (
            ROOT.parents[1]
            / "transcripts/base/terminal-bench-4.1/html-js-filter/activations/messages.json"
        ).read_text()
    )
    ts = [
        t
        for m in msgs
        if m["role"] == "assistant"
        for t in range(m["start"], m["end"])
        if TRACE.ids[t] in [413, 4265, 466, 460, 524, 321]
    ]
    scan = []
    extra = []
    for j in range(0, len(ts), 160):
        queries = ts[j : j + 160]
        z = predict(rows("model.final_norm.output", queries))
        best = z.argmax(1)
        prob = z.softmax(1)[:, 696]
        for i, t in enumerate(queries):
            scan.append(
                dict(
                    t=t,
                    operator=WORDS[TRACE.ids[t]],
                    proposes_under=int(best[i] == 696),
                    observed_under=int(TRACE.ids[t + 1] == 696),
                    p_under=float(prob[i]),
                )
            )
            if best[i] == 696 and TRACE.ids[t + 1] != 696:
                extra.append(t + 1)
        if j % 800 == 0:
            print(j, len(extra), flush=True)
    save("forecast-scan.csv", scan)
    print(len(scan), extra, flush=True)
    if extra:
        buf = cache(max(extra) + 1)
        save(
            "forecast-extra.csv",
            run_paths(buf, [(t, d) for d in [1, 2, 3, 4] for t in extra], pending=696),
        )


if __name__ == "__main__":
    run()
