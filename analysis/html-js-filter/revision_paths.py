"""Direct, frozen sparse reads from successive proposals and nearby controls."""

import torch
import torch.nn.functional as F

import attention as att
from readouts import TRACE, VOC, WORDS, lineno, maps, rows, save, text
from weights import QSA, initialize, weight

L1290 = dict(
    diagnosis=(24645, 24743),
    example=(24722, 24743),
    A=(24743, 24760),
    A_condition=(24747, 24753),
    A_test=(24753, 24760),
    B=(24760, 24785),
    B_marker=(24760, 24763),
    B_call=(24779, 24784),
    C=(24785, 24810),
    C_marker=(24785, 24789),
    C_call=(24800, 24805),
    BC=(24760, 24810),
    ABC=(24743, 24810),
    line=(24645, 24813),
)
LOCAL = dict(
    first_SC=(27642, 27643), other_SC=(27657, 27658), def_url=(27613, 27614), startswith=(27674, 27675)
)
CASES = {
    24778: (" url", " the", L1290),
    24799: (" url", " any", L1290),
    27672: (" flat", ' "', L1290),
    27673: (".startswith", ".contains", L1290),
    27738: (' "', ' "="', L1290),
    27750: ("url", '=",', L1290),
    27759: (" _", " tail", L1290),
    27760: ("url", "SC", {**L1290, **LOCAL}),
    25775: (" for", " while", dict(old=(25160, 25182), new=(25182, 25192))),
    26940: ("html", "l", dict(old=(26205, 26219), new=(26359, 26378), other=(26378, 26394))),
    27129: (
        "\\u",
        "\\xa",
        dict(old=(26976, 27010), new=(27035, 27103), old_key=(26990, 26991), new_key=(27056, 27057)),
    ),
    29281: (
        " tag",
        " del",
        dict(
            old=(22168, 22185),
            new=(22185, 22283),
            decision=(22283, 22338),
            reminder=(24813, 24819),
            local=(29264, 29271),
        ),
    ),
    33164: (" _", " SC", L1290),
    34017: (" _", " SC", L1290),
    34030: (
        " return",
        " if",
        dict(
            old=(33434, 33478),
            doubt=(33478, 33632),
            new=(33632, 33698),
            decision=(33769, 33805),
            draft=(33176, 33187),
            draft_if=(33177, 33178),
        ),
    ),
}


def run():
    qs = list(CASES)
    n = att.N = max(qs) + 1
    att.POS = torch.tensor(qs)
    angles = torch.outer(torch.arange(n), 1e7 ** (-torch.arange(0, 64, 2).float() / 64)).repeat(1, 2)
    att.COS, att.SIN = angles.cos(), angles.sin()
    w = VOC.tensor("lm_head.weight")
    R = maps(True)
    ref = rows("model.final_norm.output", qs)
    final = rows("model.layers.39.output", qs)

    def readout(x):
        def w(name):
            return weight("model.language_model.hyper_connection_mixer." + name + ".weight").float()

        norm = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        norm = (norm * (1 + w("hc_norm").view(4, -1))).flatten(-2)
        gate = (F.silu(norm @ w("input_mix_weight_down").T / 4) @ w("input_mix_weight_up").T).sigmoid()
        return (gate * norm).view(*x.shape).mean(-2)

    d = torch.stack(
        [w[WORDS.index(a)].float() - w[WORDS.index(b)].float() for a, b, _ in CASES.values()]
    )
    base = (readout(final) * d).sum(-1)
    recorded = (ref * d).sum(-1)
    records, stats = [], []
    effects = []
    for layer in QSA:
        site = f"model.layers.{layer}"

        def get(k):
            return weight(f"model.language_model.layers.{layer}.self_attn.{k}.weight").float()

        x = TRACE.read_site(site + ".self_attn.input", 0, n)[0].float()
        obj = att.attention(layer, x, R, w)
        keys, p = obj["indices"], obj["p"]
        gate = att.bf(x[qs] @ get("q_proj").T).view(-1, 16, 512)[:, :, 256:].sigmoid()
        v = att.bf(x @ get("v_proj").T).view(n, 2, 256)
        h = rows(f"model.layers.{layer - 1}.output", qs)
        _, inj = att.mix(h, f"layers.{layer}.attn_hyper_connection")
        test, _ = att.mix(
            att.bf(h + obj["write"][:, None] * inj[:, :, None]), f"layers.{layer}.mlp_hyper_connection"
        )
        target = rows(site + ".mlp.input", qs)
        for j, q in enumerate(qs):
            stats.append(
                dict(
                    layer=layer,
                    q=q,
                    cos=float(F.cosine_similarity(test[j], target[j], dim=0)),
                    reconstructed=float(base[j]),
                    recorded=float(recorded[j]),
                )
            )
        rows_layer = []
        edits = []
        js = []
        for j, q in enumerate(qs):
            a, b, spans = CASES[q]
            for label, (lo, hi) in spans.items():
                if hi > q:
                    continue
                m = (keys[j] >= lo) & (keys[j] < hi)
                hit = (p[j] * m[None]).sum(-1, keepdim=True)
                dp = p[j] * (m.float()[None] - hit) / (1 - hit).clamp_min(1e-7)
                delta = torch.cat([dp[8 * k : 8 * k + 8] @ v[keys[j], k] for k in range(2)])
                edits.append((gate[j] * delta).flatten())
                js.append(j)
                head = int(hit.argmax())
                peak = int(keys[j, (p[j, head] * m).argmax()]) if hit.max() > 0 else -1
                rows_layer.append(
                    dict(
                        q=q,
                        line=lineno(q),
                        plus=a,
                        minus=b,
                        span=label,
                        lo=lo,
                        hi=hi,
                        layer=layer,
                        selected=int(m.sum()),
                        mean_mass=float(hit.mean()),
                        head=head,
                        head_mass=float(hit.max()),
                        peak=peak,
                        piece=text(peak, peak + 1) if peak >= 0 else "",
                    )
                )
        delta = (torch.stack(edits) @ get("o_proj").T)[:, None] * inj[js, :, None]
        effects.append(delta)

        def measure(change):
            return (readout(final[js] - change) * d[js]).sum(-1)

        for r, g, j in zip(rows_layer, measure(delta), js):
            records.append(dict(**r, shift_toward_plus=float(base[j] - g)))
        print(layer, min(r["cos"] for r in stats), flush=True)
    summary = []
    for i, (r, g, j) in enumerate(zip(rows_layer, measure(torch.stack(effects).sum(0)), js)):
        matches = [m for m in records if m["q"] == r["q"] and m["span"] == r["span"]]
        top = max(matches, key=lambda m: m["head_mass"])
        summary.append(
            dict(
                **{k: r[k] for k in ["q", "line", "plus", "minus", "span", "lo", "hi"]},
                recorded=float(recorded[j]),
                unmasked=float(base[j]),
                masked=float(g),
                support=float(base[j] - g),
                mean_mass=sum(m["mean_mass"] for m in matches) / len(matches),
                strongest_layer=top["layer"],
                head=top["head"],
                peak=top["peak"],
                piece=top["piece"],
                head_mass=top["head_mass"],
            )
        )
    save("revision-direct.csv", summary)
    save("revision-layers.csv", records)
    save("revision-validation.csv", stats)


if __name__ == "__main__":
    initialize(QSA, include_head=False)
    run()
