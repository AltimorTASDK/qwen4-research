"""Separate rotary phase precision, rotation rounding and relative distance."""

import torch

from address import D, S, U, finish, state
from forecast_draft import a, bf, cache, fuse, mix, rms, rotate
from forecast_gate import gather, projections
from forecast_lens import ID, SC, URL, T
from readouts import TRACE, WORDS, save


def rot64(x, index):
    angles = index.double()[:, None] * (1e7 ** (-torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    phase = angles.repeat(1, 2)[:, None, :]
    part = x[:, :, :64].double()
    rotated = torch.cat([-part[:, :, 32:], part[:, :, :32]], -1)
    return torch.cat([phase.cos() * part + phase.sin() * rotated, x[:, :, 64:].double()], 2).float()


def run():
    rows = []

    def record(label, off, ix, q, k, baseline, st=None):
        qpos = torch.tensor([T - 1 if st is not None else T])

        def scores(q, k):
            return torch.einsum("bhd,nhd->bhn", q, k.repeat_interleave(8, 1)) / 16

        q64, k64 = rot64(q, qpos), rot64(k, ix)
        variants = {
            "reconstructed": scores(rotate(q, qpos), rotate(k, ix)),
            "fp64_angles_bf16_output": scores(bf(q64), bf(k64)),
            "fp64_angles": scores(q64, k64),
            "relative_fp64": scores(q, rot64(k, ix - qpos)),
            "no_rotation": scores(q, k),
        }
        # Anchor tiny projection differences, including different GEMM shapes.
        edits = {name: (z - variants["reconstructed"]) + baseline for name, z in variants.items()}
        predicted = finish(st, torch.cat(list(edits.values()))) if st else None
        for j, (name, z) in enumerate(edits.items()):
            p = z[0].softmax(1)
            m = p.mean(0)
            r = dict(
                site=label,
                edit=name,
                source_u=float(m[ix == U + off]),
                source_s=float(m[ix == S + off]),
                source_d=float(m[ix == D + off]),
                avg_tv=float((baseline.softmax(2) - p).abs().sum(-1).mean() / 2),
                best="",
                p_url="",
                p_cap="",
                p_SC="",
            )
            if st:
                prob = predicted[j].softmax(0)
                r.update(
                    best=WORDS[prob.argmax()],
                    p_url=float(prob[URL]),
                    p_cap=float(prob[ID["URL"]]),
                    p_SC=float(prob[SC]),
                )
            rows.append(r)

    st = state(cache(T + 1), T, 1)
    ix = st["ix"]
    h = TRACE.read_site("model.layers.39.output", 0, T)[0].float()[ix]
    x = mix(fuse(h, [TRACE.ids[t + 1] for t in ix]), "layers.0.attn_hyper_connection")[0]
    k = rms(bf(x @ a("k_proj").T).view(-1, 2, 256), a("k_norm"))
    record("mtp", 0, ix, st["q"], k, st["logits"], st)
    for layer in [35, 39]:
        pos = torch.tensor([T])
        _, iq, ik, q0, _, _, keys, values, w = projections(layer, pos)
        ii, _, _, logits = gather(pos, iq, ik, q0, keys, values)
        valid = logits[0, 0].isfinite()
        ix = ii[0, valid]
        x = TRACE.read_site(f"model.layers.{layer}.self_attn.input", 0, T + 1)[0]
        q = rms(bf(x[pos].float() @ w("q_proj").T).view(1, 16, 512)[:, :, :256], w("q_norm"))
        k = rms(bf(x[ix].float() @ w("k_proj").T).view(-1, 2, 256), w("k_norm"))
        record(layer, 1, ix, q, k, logits[:, :, valid])
    save("address-precision.csv", rows)


if __name__ == "__main__":
    run()
