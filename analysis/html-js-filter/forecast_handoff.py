"""Fix the rollout and swap one auxiliary pre-mixer stream for the main model's state."""

import torch

from forecast_draft import cache
from forecast_lens import ID, SC, URL, T
from forecast_rollout import draft_step, predict
from readouts import TRACE, WORDS, rows, save


def run():
    buf = cache(T + 8)
    saved = rows("model.layers.39.output", list(range(T - 4, T)))
    records = []
    for start in [T - 4, T - 3, T - 2]:
        jobs = [(-1, 0)] + [(t, mask) for t in range(start + 1, T) for mask in [1, 2, 4, 8, 15, 11, 13]]
        n = len(jobs)
        past = []
        h = saved[start - T].expand(n, -1, -1)
        outs = []
        for t in range(start, T):
            batch = torch.tensor(
                [[t == s and (mask >> i) & 1 for i in range(4)] for s, mask in jobs], dtype=torch.bool
            )
            h = torch.where(batch[:, :, None], saved[t - T], h)
            h, out, _, keys, p = draft_step(h, torch.full((n,), t), [TRACE.ids[t + 1]] * n, buf, past)
            outs.append(out)
        scores = predict(torch.cat(outs)).view(T - start, n, -1)
        for j, (pos, mask) in enumerate(jobs):
            s = scores[-1, j]
            pr = s.softmax(0)
            records.append(
                dict(
                    start=start,
                    swap_at=pos,
                    branches="".join(str(i) for i in range(4) if mask & (1 << i)),
                    correct_prefix=int(
                        scores[:-1, j].argmax(-1).tolist() == TRACE.ids[start + 2 : T + 1]
                    ),
                    best=WORDS[s.argmax()],
                    p_url=float(pr[URL]),
                    p_cap=float(pr[ID["URL"]]),
                    p_SC=float(pr[SC]),
                    gap=float(s[URL] - s[SC]),
                    family=float(torch.logsumexp(s[[URL, ID["URL"]]], 0) - s[SC]),
                    url_mass=float((p[j] * (keys[j] == 27613)).sum(-1).mean()),
                    match_mass=float((p[j] * (keys[j] == 27642)).sum(-1).mean()),
                )
            )
    save("forecast-handoff.csv", records)


if __name__ == "__main__":
    run()
