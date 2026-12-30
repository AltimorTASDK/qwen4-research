"""Decompose Gated DeltaNet writes at the two queries, using stored attention inputs."""
import torch
from torch.nn import functional as F
from weights import weight, CACHE, DELTA
from readouts import TARGETS, TRACE, rows, maps, save, START, CONTAINS
from attention import bf, mix
from sources import SPANS

N = max(TARGETS)+1
torch.set_num_threads(6)


def unit(x):
    return x*(x.square().sum(-1,keepdim=True)+1e-6).rsqrt()


def delta(l, targets=TARGETS, spans=None, return_values=False):
    n = max(targets)+1
    def w(k):
        return weight(f"model.language_model.layers.{l}.linear_attn."+k).float()
    x = TRACE.read_site(f"model.layers.{l}.linear_attn.input",0,n)[0].float()
    a = bf(x @ w("in_proj_a.weight").T)
    beta = bf(x @ w("in_proj_b.weight").T).sigmoid()
    decay = -w("A_log").exp()*F.softplus(a+w("dt_bias"))
    z = bf(x[targets] @ w("in_proj_z.weight").T).sigmoid().view(-1,32,128)
    filt = w("conv1d.weight").view(8192,4)
    mat = w("in_proj_qkv.weight")
    # Project the trailing states. Earlier states are irrelevant once even the slowest
    # cumulative per-head decay has fallen below exp(-28). Allow for conv history.
    def first(t):
        rev = decay[:t+1].flip(0).cumsum(0).amax(1)
        return max(0,t-int((rev>-28).sum())-1)
    start = min(map(first,targets))
    left = max(0,start-3)
    # Only queries at the selected targets are needed.
    def convolve(h, startdim, enddim):
        r = bf(h @ mat[startdim:enddim].T)
        kernel = filt[startdim:enddim]
        c = sum(r[i:len(r)-3+i]*kernel[:,i] for i in range(4))
        return bf(F.silu(c))
    q = torch.stack([convolve(x[t-3:t+1],0,2048)[0] for t in targets])
    q = unit(q.view(-1,16,128)).repeat_interleave(2,dim=1)/(128**.5)
    kv = convolve(F.pad(x[left:],(0,0,max(0,3-start),0)),2048,8192)
    k = unit(kv[:,:2048].reshape(-1,16,128))
    v = kv[:,2048:].reshape(-1,32,128)
    # Work backwards from each query. For a fixed set of keys, beta and decay,
    # this is the effective coefficient of each post-convolution value in S_t^T q.
    coeff = torch.zeros((len(targets),n,32))
    d = decay.exp()
    for j,t in enumerate(targets):
        r = q[j].clone()
        for i in range(t,first(t)-1,-1):
            ki = k[i-start].view(16,1,128)
            c = beta[i]*(ki*r.view(16,2,128)).sum(-1).flatten()
            coeff[j,i] = c
            r = (r - (ki*c.view(16,2,1)).reshape(32,128)) * d[i,:,None]
    y = torch.einsum("bth,thd->bhd",coeff[:,start:],v)
    out = w("out_proj.weight")
    norm = w("norm.weight")
    def project(raw):
        scaled = raw * (raw.square().mean(-1,keepdim=True)+1e-6).rsqrt()
        return (scaled*norm*z).flatten(-2) @ out.T
    aout = project(y)
    masked = {}
    if spans is None:
        spans = {k:SPANS[k] for k in ("987","1107","1257","1257-start","1290","1290-exception","1290-fix")}
    for name,(a,b) in spans.items():
        a = max(a,start)
        if b > a and a<n:
            part = torch.einsum("bth,thd->bhd",coeff[:,a:b],v[a-start:b-start])
            masked[name] = aout-project(y-part)
        else:
            masked[name] = torch.zeros_like(aout)
    result = dict(write=aout,masked=masked,start=start,coeff=coeff)
    if return_values:
        result.update(v=v, y=y, norm=norm, z=z, out=out)
    return result


def main():
    from weights import QSA
    rs, mid = maps(), maps(True)
    head = weight("lm_head.weight")
    direction=head[START].float()-head[CONTAINS].float()
    resid = torch.load(CACHE/"resid.pt",weights_only=True)["h"]
    result = []
    for l in sorted(DELTA+QSA):
        if l==39:
            continue
        if l in DELTA:
            path = CACHE/f"delta{l}.pt"
            if not path.exists():
                torch.save(delta(l),path)
            obj = torch.load(path,weights_only=True)
            write=obj["write"]
        else:
            from attention import QUERIES
            obj = torch.load(CACHE/f"qsa{l}.pt",mmap=True,weights_only=True)
            write = obj["write"][[QUERIES.index(i) for i in TARGETS]]
        h = resid[l-1]
        _, inj = mix(h, f"layers.{l}.attn_hyper_connection")
        hmid = h + inj[:,:,None]*write[:,None]
        computed, mi = mix(bf(hmid), f"layers.{l}.mlp_hyper_connection")
        ref = rows(f"model.layers.{l}.mlp.input",TARGETS)
        base,_ = mix(h, f"layers.{l}.mlp_hyper_connection")
        # Least squares estimate of the common MLP write from four branch updates.
        moe = ((resid[l]-hmid)*mi[:,:,None]).sum(1)/mi.square().sum(1,keepdim=True)
        residual = resid[l]-hmid-mi[:,:,None]*moe[:,None]
        for j,t in enumerate(TARGETS):
            def gap(x, R):
                return float(x[j] @ R[l].T @ direction)
            row=dict(query=t,layer=l,kind="linear" if l in DELTA else "QSA",
                     mlp_cos=float(F.cosine_similarity(computed[j],ref[j],dim=0)),
                     change_error=float((computed[j]-ref[j]).norm()/(ref[j]-base[j]).norm()),
                     fit_error=float(residual[j].norm()/(resid[l,j]-hmid[j]).norm()),
                     attn_gap=gap(write,mid),moe_gap=gap(moe,rs),
                     map_change=gap(h[:,0],rs)-gap(h[:,0],{l:rs[l-1]}),
                     attn_stream0=gap(hmid[:,0]-h[:,0],rs),
                     moe_stream0=gap(resid[l,:,0]-hmid[:,0],rs))
            for name in ("987","1107","1257","1257-start","1290","1290-exception","1290-fix"):
                row["masked_"+name]=gap(obj["masked"][name],mid) if l in DELTA and SPANS[name][1]<=t else ""
            result.append(row)
        print(l,obj.get('start','qsa'),[[round(r[k],5) for k in ['mlp_cos','change_error','attn_gap','moe_gap']] for r in result[-2:]],flush=True)
        save("decomposition.csv",result)


if __name__=="__main__":
    main()
