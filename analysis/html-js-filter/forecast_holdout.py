"""Estimate the same auxiliary forecasts at other operators followed by space-underscore."""

from forecast_draft import cache
from forecast_rollout import run_paths
from readouts import TRACE, save


def holdout():
    return [
        i
        for i in range(5, len(TRACE.ids) - 1)
        if TRACE.ids[i] == 696 and TRACE.ids[i - 1] in [4265, 466, 460, 524, 321]
    ]


if __name__ == "__main__":
    ts = holdout()
    buf = cache(max(ts) + 1)
    save("forecast-holdout.csv", run_paths(buf, [(t, d) for d in [1, 2, 3, 4] for t in ts]))
    print(len(ts))
