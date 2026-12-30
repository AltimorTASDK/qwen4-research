"""Which main-network sparse reads already bias the next name before the underscore?"""

import torch
import torch.nn.functional as F

import attention as att
from forecast_draft import cache
from forecast_lens import ID, SC, URL, T
from forecast_rollout import HEAD, draft_step, predict
from readouts import TRACE, WORDS, maps, rows, save
from weights import QSA, weight

SPANS = {
    "match_SC": (27642, 27643),
    "search_SC": (27657, 27658),
    "def_url": (27613, 27614),
    "match_if": (27640, 27641),
    "match_under": (27641, 27642),
    "match_prefix": (27640, 27643),
    "match_line": (27639, 27654),
    "search_line": (27654, 27671),
    "first_test": (27639, 27671),
    "earlier_data": (27671, 27737),
    "def_line": (27611, 27620),
    "A": (24743, 24760),
    "B": (24760, 24785),
    "C": (24785, 24810),
    "BC": (24760, 24810),
    "B_call": (24779, 24784),
    "setup": (27737, 27755),
    "recent": (27755, T),
    "if": (27759, 27760),
    "indent": (27758, 27759),
    "newline": (27757, 27758),
}
ts = list(range(T - 4, T + 1))


def main():
    att.POS = torch.tensor(ts)
    R = maps(True)
    edits = []
    log = []
    for layer in QSA:

        def w(key):
            return weight(f"model.language_model.layers.{layer}.self_attn.{key}.weight").float()

        x = TRACE.read_site(f"model.layers.{layer}.self_attn.input", 0, att.N)[0].float()
        o = att.attention(layer, x, R, HEAD)
        h = rows(f"model.layers.{layer - 1}.output", ts)
        _, inj = att.mix(h, f"layers.{layer}.attn_hyper_connection")
        check, _ = att.mix(
            att.bf(h + inj[:, :, None] * o["write"][:, None]), f"layers.{layer}.mlp_hyper_connection"
        )
        cos = F.cosine_similarity(check, rows(f"model.layers.{layer}.mlp.input", ts), dim=-1)
        keys = o["indices"]
        v = att.bf(x @ w("v_proj").T).view(-1, 2, 256)
        gate = att.bf(x[ts] @ w("q_proj").T).view(-1, 16, 512)[:, :, 256:].sigmoid()
        current = []
        for j, t in enumerate(ts):
            mask = torch.stack([(keys[j] >= a) & (keys[j] < min(b, t)) for a, b in SPANS.values()])[
                :, None
            ]
            p = o["p"][j]
            m = (mask * p).sum(-1, keepdim=True)
            dp = p * (mask.float() - m) / (1 - m).clamp_min(1e-7)
            dy = torch.cat([dp[:, g * 8 : g * 8 + 8] @ v[keys[j], g] for g in range(2)], 1)
            write = (dy * gate[j]).flatten(1) @ w("o_proj").T
            current.append(-write[:, None] * inj[j, :, None])
            for i, name in enumerate(SPANS):
                log.append(
                    dict(
                        t=t,
                        layer=layer,
                        span=name,
                        mean_mass=float(m[i].mean()),
                        head=int(m[i].argmax()),
                        head_mass=float(m[i].max()),
                        branch2_injection=float(inj[j, 2]),
                        cos=float(cos[j]),
                    )
                )
        edits.append(torch.stack(current))
        print("paths", layer, flush=True)
    save("forecast-reads.csv", log)
    buf = cache(T + 2)
    base = rows("model.layers.39.output", ts)
    records = []
    for j, t in enumerate(ts):
        variants = [("none", "none", torch.zeros_like(base[j]))]
        for i, name in enumerate(SPANS):
            if SPANS[name][0] >= t:
                continue
            variants.append(("all", name, sum(e[j, i] for e in edits)))
            if name in [
                "match_SC",
                "def_url",
                "match_line",
                "match_under",
                "BC",
                "B_call",
                "A",
                "first_test",
                "recent",
            ]:
                variants.extend((layer, name, e[j, i]) for layer, e in zip(QSA, edits) if layer >= 23)
        for start in range(0, len(variants), 18):
            batch = variants[start : start + 18]
            h = base[j] + torch.stack([e for _, _, e in batch])
            true = att.mix(h, "hyper_connection_mixer")
            main_logits = predict(true)
            past = []
            for pos in range(t, T):
                h, vec, _, _, _ = draft_step(
                    h, torch.full((len(h),), pos), [TRACE.ids[pos + 1]] * len(h), buf, past
                )
            scores = predict(vec) if t < T else main_logits
            for (layer, name, e), s, m in zip(batch, scores, main_logits):
                p = s.softmax(0)
                records.append(
                    dict(
                        t=t,
                        layer=layer,
                        span=name,
                        steps=T - t,
                        main_next=WORDS[m.argmax()],
                        p_next=float(m.softmax(0)[TRACE.ids[t + 1]]),
                        winner=WORDS[s.argmax()],
                        p_url=float(p[URL]),
                        p_cap=float(p[ID["URL"]]),
                        p_SC=float(p[SC]),
                        gap=float(s[URL] - s[SC]),
                        gap_casefold=float(torch.logsumexp(s[[URL, ID["URL"]]], 0) - s[SC]),
                        norm=float(e.norm()),
                    )
                )
        print("done", t, flush=True)
    save("forecast-paths.csv", records)


if __name__ == "__main__":
    main()
