"""Trace individual attention writes back to selected keys or DeltaNet value positions."""
from tail_lens import GROUP, W, MID, INDEX, T, TRACE, text, lineno, save, decompose, mix, torch
from tail_writes import SPANS
from weights import CACHE, QSA
from delta import delta

CUE_NAMES=['again','recursive','prefix','match']
CUES=torch.stack([W[GROUP[k]].float().mean(0) for k in CUE_NAMES]+[W[3423].float()-W[1050].float()])
CUE_NAMES.append('SC_minus_url')
def inspect_delta(l):
    path=CACHE/f'attribution{l}.pt'
    if path.exists():
        return torch.load(path,weights_only=True)
    obj=delta(l,[T],{},return_values=True)
    start=obj['start']
    y,coeff=obj['y'][0],obj['coeff'][0,start:]
    gate=obj['z'][0]*obj['norm']*(y.square().mean(-1,keepdim=True)+1e-6).rsqrt()
    directions=(CUES@MID[l]@obj['out']).view(len(CUE_NAMES),32,128)*gate
    # Additive by head and post-convolution value at fixed keys, gates and RMS.
    effect=torch.einsum('thd,ahd->ath',obj['v'],directions)*coeff
    scores=CUES@MID[l]@obj['write'][0]
    assert (effect.sum((1,2))-scores).abs().max()<1e-4
    out=dict(effect=effect,start=start)
    torch.save(out,path)
    return out

def delta_sources():
    heads,positions,spans=[],[],[]
    for l in (16,18,24):
        obj=inspect_delta(l)
        for cue,mat in zip(CUE_NAMES,obj['effect']):
            start=obj['start']
            for j,val in enumerate(mat.sum(0)):
                heads.append(dict(layer=l,cue=cue,head=j,contribution=float(val)))
            per=mat.sum(1)
            for ix in per.abs().topk(20).indices:
                p=int(ix)+start
                positions.append(dict(layer=l,cue=cue,position=p,line=lineno(p),value=float(per[ix]),piece=text(p,p+1),window=text(p-3,p+1)))
            for name,(a,b) in SPANS.items():
                spans.append(dict(layer=l,cue=cue,source=name,contribution=float(per[max(a-start,0):max(b-start,0)].sum())))
    save('tail-delta-heads.csv',heads)
    save('tail-delta-values.csv',positions)
    save('tail-delta-spans.csv',spans)

def paths():
    final=TRACE.read_site('model.layers.39.output',T,T+1)[0,0].float()
    def gap(h):
        return mix(h,'hyper_connection_mixer')@CUES[-1]
    unmodified=gap(final)
    baseline=TRACE.read_site('model.final_norm.output',T,T+1)[0,0].float()@CUES[-1]
    print('original vs reconstructed gap',float(baseline),float(unmodified))
    records=[]
    effects=[]
    stream=[]
    for l in sorted(QSA+[16,18,20,21,22,24,25,26]):
        d=decompose(l)
        a=d['a'][None]*d['ai'][:,None]
        m=d['h1']-d['h']-a
        g=unmodified-gap(final-torch.stack([a,m,a+m]))
        stream.append(dict(layer=l, attention=float(g[0]),moe=float(g[1]),both=float(g[2]),
                      a_inject=d['ai'].tolist(),m_inject=d['mi'].tolist(),**{k:v for k,v in d['stats'].items() if k!='layer'}))
        removed=torch.stack([d['removed'][k] for k in SPANS])
        injections=removed[:,None]*d['ai'][None,:,None]
        gap_effect=unmodified-gap(final-injections)
        if l in QSA:
            effects.append(injections)
        output=removed@MID[l].T@CUES.T if l<39 else None
        for i,(name,(a,b)) in enumerate(SPANS.items()):
            mass,peak,head,top='','','',''
            if l in QSA:
                match=((d['keys']>=a)&(d['keys']<b))
                subtotal=d['probs']*match
                mass=float(subtotal.sum(1).mean())
                peak=float(subtotal.sum(1).max())
                if peak:
                    head=int(subtotal.sum(1).argmax())
                    top=int(d['keys'][subtotal[head].argmax()])
            row=dict(layer=l,source=name,mean_mass=mass,peak_mass=peak,head=head,key=top,direct=float(gap_effect[i]))
            row.update({k:float(output[i,j]) if output is not None else '' for j,k in enumerate(CUE_NAMES)})
            records.append(row)
    for name,v in zip(SPANS,unmodified-gap(final-torch.stack(effects).sum(0))):
        row=dict.fromkeys(records[0],'')
        row.update(layer='QSA_all',source=name,direct=float(v))
        records.append(row)
    save('tail-paths.csv',records)
    save('tail-direct.csv',stream)

if __name__=='__main__':
    paths()
    delta_sources()
