"""Cross the same MTP layer's attention outputs at the last step. Recompute the MoE."""

import torch

from forecast_draft import a, bf, cache, expert, mix
from forecast_lens import ID, SC, URL, T
from forecast_rollout import draft_step, predict
from readouts import TRACE, WORDS, rows, save


def prepare(buf, steps, block=None):
    h = rows("model.layers.39.output", [T - steps])
    past = []
    history = []
    for t in range(T - steps, T):
        capture = {}
        h, out, _, keys, p = draft_step(
            h,
            torch.tensor([t]),
            [TRACE.ids[t + 1]],
            buf,
            past,
            block=block if t == T - 1 else None,
            capture=capture,
        )
        history.append(out)
    capture.update(out=out, keys=keys, p=p, history=torch.cat(history))
    return capture


def measure(out):
    data = []
    for s in predict(out):
        p = s.softmax(0)
        data.append(
            dict(
                best=WORDS[s.argmax()],
                p_url=float(p[URL]),
                p_cap=float(p[ID["URL"]]),
                p_SC=float(p[SC]),
                family=float(torch.logsumexp(s[[URL, ID["URL"]]], 0) - s[SC]),
            )
        )
    return data


def cross(src, dst):
    # Only the already gated attention head outputs change, preserving the
    # recipient's stream injection, unless the full write is transplanted.
    writes = [dst["write"], src["write"]]
    labels = ["clean", "all_with_injection"]
    heads = dst["heads"].repeat(17, 1, 1)
    heads[0] = src["heads"][0]
    for i in range(16):
        heads[i + 1, i] = src["heads"][0, i]
    writes.append(bf(heads.flatten(1) @ a("o_proj").T)[:, None] * dst["inject"][:, :, None])
    labels += ["all_heads", *range(16)]
    z = bf(dst["fused"] + torch.cat(writes))
    u, alpha = mix(z, "layers.0.mlp_hyper_connection")
    result = bf(z + expert(u)[:, None] * alpha[:, :, None])
    out = mix(result, "hyper_connection_mixer")
    return [dict(swap=name, **r) for name, r in zip(labels, measure(out))]


def run():
    buf = cache(T + 2)
    states = {d: prepare(buf, d) for d in range(1, 5)}
    for d, v in states.items():
        assert predict(v["history"]).argmax(-1).tolist()[:-1] == TRACE.ids[T - d + 2 : T + 1]
    records = []
    for donor, dest in [(3, 1), (4, 1), (1, 3), (3, 2), (2, 3), (1, 4)]:
        for row in cross(states[donor], states[dest]):
            records.append(dict(donor=donor, dest=dest, **row))
    save("forecast-cross.csv", records)
    # Each MTP key combines a main state at i and the embedding at i+1.
    # Only affect the last MTP query, which receives the same underscore.
    groups = {
        "none": [],
        "def_first": [27612],
        "def_second": [27613],
        "def_pair": [27612, 27613],
        "match_first": [27641],
        "match_second": [27642],
        "match_pair": [27641, 27642],
        "both_SC": [27641, 27642, 27656, 27657],
        "both_lines": list(range(27638, 27671)),
        "A": list(range(24742, 24760)),
        "BC": list(range(24759, 24810)),
    }
    records = []
    for steps, s in states.items():
        for name, block in groups.items():
            mass = float((s["p"] * torch.isin(s["keys"], torch.tensor(block))).sum(-1).mean())
            x = prepare(buf, steps, block) if block else s
            records.append(dict(steps=steps, blocked=name, orig_mass=mass, **measure(x["out"])[0]))
    save("forecast-keys.csv", records)


if __name__ == "__main__":
    run()
