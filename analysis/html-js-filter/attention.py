"""Reconstruct selected QSA rows from recorded module inputs without running Qwen."""
import torch
import torch.nn.functional as F
from weights import CACHE, QSA, weight
from readouts import TRACE, START, CONTAINS, TARGETS, maps, rows, save

# Before and at the decisions, the subsequent reasoning, and the separate tail test.
QUERIES = [24207,24242,24247,24248,24252,24256,24257,24278,*range(24282,24292),
           24684,24688,24695,24700,24703,24705,24707,24714,24720,24724,24728,
           24730,24732,24733,24737,24738,24739,24741,24743,24745,24750,24752,24775,24806,
           27618,27621,27632,27645,27659,27662,27664,*range(27668,27679),
           *range(27733,27753),27759,27760,27761,27763,27766]
POS = torch.tensor(QUERIES)
N = max(QUERIES)+1
ANGLE = torch.outer(torch.arange(N), 1e7 ** (-torch.arange(0,64,2).float()/64)).repeat(1,2)
COS, SIN = ANGLE.cos(), ANGLE.sin()


def bf(x):
    return x.bfloat16().float()


def rms(x, g):
    return bf(x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + g))


def rope(x, i):
    a, b, other = x.split([32,32,x.size(-1)-64], dim=-1)
    y = x[..., :64] * COS[i,None] + torch.cat([-b,a],-1) * SIN[i,None]
    return torch.cat([bf(y), other],-1)


def mix(x, prefix):
    def w(name):
        return weight("model.language_model."+prefix+"."+name+".weight").float()
    norm = rms(x, w("hc_norm").view(4,-1)).flatten(-2)
    hidden = F.silu(norm @ w("input_mix_weight_down").T / 4)
    gate = (hidden @ w("input_mix_weight_up").T).sigmoid()
    out = (gate * norm).view(*x.shape).mean(-2)
    if prefix == "hyper_connection_mixer":
        return out
    inj = 2*(norm @ w("block_inject_weight").T / 4).sigmoid()
    return out, inj


def attention(l, x, r, head):
    prefix = f"model.language_model.layers.{l}.self_attn."
    def w(k):
        return weight(prefix + k + ".weight").float()
    # Compressed index keys pool each complete quartet before normalization and RoPE.
    idx = w("indexer.index_qk_proj")
    iq = bf(x[POS] @ idx[:512].T).view(-1,4,128)
    iq = rope(rms(iq,w("indexer.q_layernorm")), POS)
    g = N//4
    ik = bf(x[:g*4] @ idx[512:].T).view(g,4,128)
    ik = rope(rms(bf(ik.mean(1)),w("indexer.k_layernorm"))[:,None],torch.arange(g)*4)[:,0]
    pooled = (iq @ ik.T).relu().sum(1)
    n = (POS[:,None]+1)//4
    pooled.masked_fill_(torch.arange(g)>=n,-torch.inf)
    selected = pooled.topk(512).indices
    keys = torch.cat([(4*selected[...,None]+torch.arange(4)).flatten(1),4*n+torch.arange(3)],1)
    valid = keys<=POS[:,None]
    keys = keys.masked_fill(~valid,0)
    # Q/gate pairs are interleaved by head. KV groups serve eight heads each.
    q, gate = bf(x[POS] @ w("q_proj").T).view(-1,16,512).chunk(2,-1)
    q = rope(rms(q,w("q_norm")),POS)
    k = rope(rms(bf(x @ w("k_proj").T).view(-1,2,256),w("k_norm")),torch.arange(N))
    v = bf(x @ w("v_proj").T).view(-1,2,256)
    o = w("o_proj")
    # Relative scores on a single QSA write, using R_mid, before later nonlinearities.
    if l < 39:
        direction = (head[START].float()-head[CONTAINS].float()) @ r[l] @ o
    else:
        direction = torch.zeros(4096)
    probs, agg, signals = [], [], []
    for j in range(2):
        s = slice(j*8, j*8+8)
        scores = torch.bmm(q[:,s],k[keys,j].transpose(1,2))/16
        p = scores.masked_fill(~valid[:,None],-torch.inf).softmax(-1)
        probs.append(p)
        vals = v[keys,j]
        agg.append(torch.bmm(p, vals))
        d = direction.view(16,256)[s]*gate[:,s].sigmoid()
        signals.append(torch.bmm(d, vals.transpose(1,2)))
    y = torch.cat(agg,1) * gate.sigmoid()
    write = bf(bf(y.flatten(1)) @ o.T)
    return dict(indices=keys, p=torch.cat(probs,1), value=torch.cat(signals,1), write=write)


def check(l, result):
    points = [24286,24287,24738,27672,27673,27738,27750,27760]
    which = [QUERIES.index(t) for t in points]
    h = rows(f"model.layers.{l-1}.output",points)
    a, inj = mix(h, f"layers.{l}.attn_hyper_connection")
    ref = rows(f"model.layers.{l}.self_attn.input",points)
    hmid = bf(h + inj[:,:,None]*result["write"][which,None])
    computed, _ = mix(hmid, f"layers.{l}.mlp_hyper_connection")
    m = rows(f"model.layers.{l}.mlp.input",points)
    baseline, _ = mix(h, f"layers.{l}.mlp_hyper_connection")
    return [dict(layer=l, query=t, input_cos=float(F.cosine_similarity(a[i],ref[i],dim=0)),
                 mlp_cos=float(F.cosine_similarity(m[i],computed[i],dim=0)),
                 rel_error=float((m[i]-computed[i]).norm()/m[i].norm()),
                 change_error=float((m[i]-computed[i]).norm()/(m[i]-baseline[i]).norm()))
            for i,t in enumerate(points)]


def main():
    r = maps(mid=True)
    head = weight("lm_head.weight")
    validation = []
    for l in QSA:
        path = CACHE / f"qsa{l}.pt"
        if not path.exists() or not torch.equal(torch.load(path, mmap=True, weights_only=True)["queries"], POS):
            x = TRACE.read_site(f"model.layers.{l}.self_attn.input",0,N)[0].float()
            out = attention(l,x,r,head)
            torch.save(dict(queries=POS, **out),path)
        else:
            out = torch.load(path, weights_only=True)
            assert torch.equal(out["queries"],POS)
        stats = check(l,out)
        print(l,[(round(d["input_cos"],6),round(d["mlp_cos"],6),round(d["change_error"],5)) for d in stats],flush=True)
        validation.extend(stats)
    save("validation.csv",validation)


if __name__=="__main__":
    main()
