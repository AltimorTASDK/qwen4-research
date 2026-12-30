"""Reconstruct attention writes and inferred MoE residuals at the tail check."""
from readouts import TRACE, rows, line, save, VOC, maps
from attention import mix, bf, attention, N, QUERIES
from weights import CACHE, QSA
from delta import delta
import torch
import torch.nn.functional as F

T = 27760
LINEAR = [16,18,20,21,22,24,25,26]
assert TRACE.ids[T-1:T+2] == [413,696,3423]
SPANS = {str(i):line(i) for i in (987,1103,1107,1257,1290,1471,1473,1497,1501,1503,1505,1509,1510)}
SPANS.update({
    'first predicate':(27640,27653), 'first SC':(27642,27643),
    'second predicate':(27655,27668),'second SC':(27657,27658),
    'prefix method':(27674,27675),'suffix setup':(27737,27758),
    'prior checks':(27640,27737),'prior predicates':(27640,27669),
    'correction':(24743,24812),'current if':(27758,27760),'self':(27760,27761),
    'local function':(27611,27758),'refresh prefix':(24739,24743),
})
def decompose(l):
    path=CACHE/f"tail{l}.pt"
    if path.exists():
        return torch.load(path,weights_only=True)
    name=f'model.layers.{l}'
    h=rows(f'model.layers.{l-1}.output',[T])[0]
    h1=rows(f'{name}.output',[T])[0]
    x=rows(name+'.mlp.input',[T])[0]
    mix0,ai=mix(h,f'layers.{l}.attn_hyper_connection')
    x0,_=mix(h,f'layers.{l}.mlp_hyper_connection')
    extra={}
    if l in LINEAR:
        data=delta(l,[T],SPANS)
        a=data['write'][0]
        removed={k:v[0] for k,v in data['masked'].items()}
    else:
        from weights import weight
        xs=TRACE.read_site(name+'.self_attn.input',0,N)[0].float()
        data=attention(l,xs,maps(True),VOC.tensor('lm_head.weight'))
        ix=QUERIES.index(T)
        a=data['write'][ix]
        p=data['p'][ix]
        keys=data['indices'][ix]
        gate=bf(xs[T] @ weight(f'model.language_model.layers.{l}.self_attn.q_proj.weight').float().T).view(16,512)[:,256:].sigmoid()
        v=bf(xs[keys] @ weight(f'model.language_model.layers.{l}.self_attn.v_proj.weight').float().T).view(-1,2,256)
        o=weight(f'model.language_model.layers.{l}.self_attn.o_proj.weight').float()
        mask=torch.stack([(keys>=lo)&(keys<hi) for lo,hi in SPANS.values()])[:,None].float()
        mass=(mask*p).sum(-1,keepdim=True)
        dp=p*(mask-mass)/(1-mass).clamp_min(1e-7)
        dy=torch.cat([dp[:,i*8:i*8+8] @ v[:,i] for i in range(2)],1)
        removed=dict(zip(SPANS,((dy*gate).flatten(1)@o.T).unbind(0)))
        extra=dict(probs=p.clone(),keys=keys.clone())
    hm=h+ai[:,None]*a
    pred,mi=mix(bf(hm), f'layers.{l}.mlp_hyper_connection')
    m=((h1-hm)*mi[:,None]).sum(0)/mi.square().sum()
    err=(h1-hm-mi[:,None]*m).norm()/(h1-hm).norm()
    stats=dict(layer=l,cosine=float(F.cosine_similarity(x,pred,dim=0)),
               change_error=float((pred-x).norm()/(x-x0).norm()),fit_error=float(err))
    result=dict(h=h,h1=h1,x=x,x0=x0,a=a,ai=ai,hm=hm,m=m,mi=mi,
                removed=removed,stats=stats,**extra)
    torch.save(result,path)
    print(stats,flush=True)
    return result

if __name__=="__main__":
    for l in [16,18,24,*QSA,20,21,22,25,26]:
        decompose(l)
