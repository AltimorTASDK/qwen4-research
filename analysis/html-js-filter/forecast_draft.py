"""Offline Qwen4 auxiliary MTP reconstruction from the saved four-stream states.

At index t, combine the pre-mixer state at t with the embedding at t+1.
This predicts t+2. Further steps use only this module's returned streams.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F

from attention import bf, rms
from forecast_weights import tensor
from readouts import CACHE, TRACE

EMB = tensor("model.language_model.embed_tokens.weight")
N = TRACE.count
angles = torch.outer(torch.arange(N), 1e7 ** (-torch.arange(0, 64, 2).float() / 64)).repeat(1, 2)
COS, SIN = angles.cos(), angles.sin()


@lru_cache(None)
def w(key):
    return tensor("mtp." + key + ".weight").float()


def a(key):
    return w("layers.0.self_attn." + key)


def rotate(x, idx):
    left, right, other = x.split([32, 32, x.shape[-1] - 64], -1)
    return torch.cat(
        [bf(x[..., :64] * COS[idx, None] + torch.cat([-right, left], -1) * SIN[idx, None]), other], -1
    )


def fuse(h, following):
    e = rms(EMB[following].float(), w("pre_fc_norm_embedding"))
    h = rms(h.flatten(1), w("pre_fc_norm_hidden")).view(-1, 4, 2048)
    return bf(bf(e @ w("fc_embedding").T)[:, None] + bf(h @ w("fc_hidden").T))


def mix(h, name):
    def g(k):
        return w(name + "." + k)

    u = rms(h, g("hc_norm").view(4, -1)).flatten(1)
    gate = (F.silu(u @ g("input_mix_weight_down").T / 4) @ g("input_mix_weight_up").T).sigmoid()
    z = bf((gate * u).view(-1, 4, 2048).mean(1))
    if name == "hyper_connection_mixer":
        return z
    return z, 2 * (u @ g("block_inject_weight").T / 4).sigmoid()


def kv(x, idx):
    key = rotate(rms(bf(x @ a("k_proj").T).view(-1, 2, 256), a("k_norm")), idx)
    value = bf(x @ a("v_proj").T).view(-1, 2, 256)
    ik = bf(x @ a("indexer.index_qk_proj")[512:].T)
    return key, value, ik


def pool(ik, idx):
    u = bf(ik.mean(-2))
    return rotate(rms(u, a("indexer.k_layernorm"))[:, None], idx)[:, 0]


def cache(n, offset=0):
    # Only complete prefix K/V. The current row and any recursively
    # predicted rows will be overwritten before their first use.
    assert n <= N - 1
    ks, vs, iks = [], [], []
    for start in range(0, n, 2048):
        path = CACHE / f"forecast-kv{offset}-{start}.pt"
        stop = min(start + 2048, N - 1)
        if path.exists():
            k, v, ik = torch.load(path, mmap=True, weights_only=True)
        else:
            h = TRACE.read_site("model.layers.39.output", start, stop)[0].float()
            x = mix(fuse(h, TRACE.ids[start + 1 : stop + 1]), "layers.0.attn_hyper_connection")[0]
            k, v, ik = [u.bfloat16() for u in kv(x, torch.arange(start, stop) + offset)]
            torch.save((k, v, ik), path)
            if start % 16384 == 0:
                print("cache", start, flush=True)
        ks.append(k)
        vs.append(v)
        iks.append(ik)
    ik = torch.cat(iks)
    pooled = pool(
        ik[: len(ik) // 4 * 4].float().view(-1, 4, 128), torch.arange(0, len(ik) // 4 * 4, 4) + offset
    )
    return torch.cat(ks), torch.cat(vs), ik, pooled


def expert(x):
    def g(name):
        return w("layers.0.mlp." + name)

    z = bf(x @ g("gate").T)
    val, ids = z.topk(8)
    alpha = val.softmax(1)
    gate_up = tensor("mtp.layers.0.mlp.experts.gate_up_proj")
    down = tensor("mtp.layers.0.mlp.experts.down_proj")
    routed = torch.zeros_like(x)
    for idx in ids.unique().tolist():
        i, j = (ids == idx).nonzero(as_tuple=True)
        gate, up = bf(x[i] @ gate_up[idx].float().T).chunk(2, dim=-1)
        y = bf(bf(F.silu(gate) * up) @ down[idx].float().T)
        routed[i] += y * alpha[i, j, None]
    gate, up = [bf(x @ g("shared_expert." + name + "_proj").T) for name in ["gate", "up"]]
    shared = bf(bf(F.silu(gate) * up) @ g("shared_expert.down_proj").T)
    return bf(bf(routed) + shared * (x @ g("shared_expert_gate").T).sigmoid())


if __name__ == "__main__":
    cache(70000)
