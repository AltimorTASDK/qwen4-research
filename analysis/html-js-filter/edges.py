"""Remove source edges in one QSA layer and measure the output with later residual additions fixed."""
import torch
from weights import QSA, CACHE, weight
from readouts import TRACE, START, CONTAINS, WORDS, rows, save
from attention import QUERIES, mix, bf
from sources import SPANS

flat, quote = WORDS.index(" flat"), WORDS.index(' "')
pairs = {
    24286: (flat,quote), 24287:(START,CONTAINS),
    24738: (WORDS.index('0'), WORDS.index("url")),
    27672: (flat,quote), 27673:(START,CONTAINS),
    27738: (flat,quote), 27750:(WORDS.index('=",'),WORDS.index('url')),
    27760: (WORDS.index('SC'), WORDS.index('url')),
}
spans = {k:v for k,v in SPANS.items() if k in {"987","1103","1103-policy","1107","1257","1257-start","1290","1290-fix","1290-prefix","1290-exception","draft1"}}
qt = list(pairs)
select = [QUERIES.index(q) for q in qt]


def main():
    head = weight("lm_head.weight")
    dirs = torch.stack([head[a].float()-head[b].float() for a,b in pairs.values()])
    final = rows("model.layers.39.output",qt)
    ref = rows("model.final_norm.output",qt)
    mixed = mix(final, "hyper_connection_mixer")
    print("max abs head-gap approximation error",float(((mixed-ref)*dirs).sum(-1).abs().max()))
    records, effects = [], []
    for l in QSA:
        prefix = f"model.language_model.layers.{l}.self_attn."
        def w(name):
            return weight(prefix+name+".weight").float()
        obj = torch.load(CACHE / f"qsa{l}.pt", mmap=True,weights_only=True)
        p, keys = obj["p"][select], obj["indices"][select]
        x = TRACE.read_site(f"model.layers.{l}.self_attn.input",0,max(qt)+1)[0].float()
        gate = bf(x[qt] @ w("q_proj").T).view(-1,16,512)[:,:,256:].sigmoid()
        v = bf(x @ w("v_proj").T).view(-1,2,256)
        o = w("o_proj")
        masks = torch.stack([(keys>=a)&(keys<b) for a,b in spans.values()])
        mass = (masks[:,:,None]*p).sum(-1,keepdim=True)
        assert mass.max()<1
        # A single unmodified set of Q/K scores and retrieved indices. No replacement keys.
        delta_p = p * ((masks[:,:,None].float()-mass)/(1-mass))
        vals = []
        for i in range(2):
            vals.append(torch.einsum("mqhk,qkd->mqhd",delta_p[:,:,i*8:i*8+8],v[keys,i]))
        delta_write = (torch.cat(vals,2)*gate).flatten(2) @ o.T
        _, inj = mix(rows(f"model.layers.{l-1}.output",qt),f"layers.{l}.attn_hyper_connection")
        removed = delta_write[:,:,None,:]*inj[None,:,:,None]
        effects.append(removed)
        # Keep every other attention and MoE residual addition frozen, except final mixer.
        downstream = mix(final-removed,"hyper_connection_mixer")
        direct = ((mixed-downstream)*dirs).sum(-1)
        for i,(name,(a,b)) in enumerate(spans.items()):
            for j,q in enumerate(qt):
                if q>=b:
                    plus,minus=pairs[q]
                    records.append(dict(query=q,source=name,layer=l,positive=WORDS[plus],negative=WORDS[minus],
                                        frozen_direct_gap=float(direct[i,j]),residual_norm=float(removed[i,j].norm())))
    save("edges.csv",records)
    baseline = (mixed*dirs).sum(-1)
    combined = (mix(final-torch.stack(effects).sum(0),"hyper_connection_mixer")*dirs).sum(-1)
    summary = []
    for i,(name,(a,b)) in enumerate(spans.items()):
        for j,q in enumerate(qt):
            if q>=b:
                plus,minus=pairs[q]
                summary.append(dict(query=q,source=name,positive=WORDS[plus],negative=WORDS[minus],
                                    baseline=float(baseline[j]),masked=float(combined[i,j]),
                                    support=float(baseline[j]-combined[i,j])))
    save("combined.csv",summary)


if __name__=="__main__":
    main()
