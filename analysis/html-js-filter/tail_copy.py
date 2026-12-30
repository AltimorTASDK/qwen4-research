"""Sensitivity to specific retrieved name tokens, with and without renormalization."""
from tail_sensitivity import T, PAIR, mix_float, load_values, rows, bf
from weights import QSA, weight
from readouts import line, save, VOC, WORDS
import torch

KEYS={'function url':[27613],'SC in match':[27642],'SC in search':[27657],
      'both names':[27613,27642],'all three':[27613,27642,27657],
      'function definition':list(range(*line(1497))),
      'match line':list(range(*line(1501))),
      'search line':list(range(*line(1503))),
      'data line':list(range(*line(1505))),
      'correction':list(range(*line(1290)))}
def main():
    final=rows('model.layers.39.output',[T])[0]
    def gap(z):
        return mix_float(z,'hyper_connection_mixer')[0]@PAIR
    base=gap(final)
    print('gap',float(base))
    effects=[]
    records=[]
    states=[('original','original','original',rows('model.final_norm.output',[T])[0])]
    def remember(layer,remove):
        candidates=mix_float(final-remove,'hyper_connection_mixer')[0]
        for i,z in enumerate(candidates):
            states.append((layer,list(KEYS)[i%len(KEYS)],'zeroed' if i<len(KEYS) else 'masked',z))
    for l in QSA:
        d,k,v,w=load_values(l)
        x=rows(f'model.layers.{l}.self_attn.input',[T])[0]
        gate=bf(x@w('q_proj').T).view(16,512)[:,256:].sigmoid()
        mask=torch.stack([torch.isin(d['keys'],torch.tensor(positions)) for positions in KEYS.values()])
        p=d['probs']
        mass=(mask[:,None]*p).sum(-1,keepdim=True)
        dp0=p*mask[:,None]
        dp1=p*((mask[:,None].float()-mass)/(1-mass).clamp_min(1e-6))
        dp=torch.cat([dp0,dp1])
        dy=torch.cat([dp[:,i*8:i*8+8]@v[:,i] for i in range(2)],1)
        remove=((dy*gate).flatten(1)@w('o_proj').T)[:,None]*d['ai'][None,:,None]
        effects.append(remove)
        if l in (27,35,39):
            remember(l,remove)
        after=gap(final-remove).view(2,-1)
        for i,key in enumerate(KEYS):
            records.append(dict(layer=l,key=key,mass=float(mass[i].mean()),
                              zeroed=float(after[0,i]),masked=float(after[1,i])))
    joint=gap(final-torch.stack(effects).sum(0)).view(2,-1)
    remember('all',torch.stack(effects).sum(0))
    for i,key in enumerate(KEYS):
        records.append(dict(layer='all',key=key,mass='',zeroed=float(joint[0,i]),masked=float(joint[1,i])))
        print(records[-1],flush=True)
    save('tail-copy.csv',records)
    W=VOC.tensor('lm_head.weight')
    z=torch.stack([s[3] for s in states])
    logits=torch.cat([z@w.float().T for w in W.split(8192)],1)
    forecasts=[]
    for (l,key,mode,_),scores in zip(states,logits):
        probs=scores.softmax(0)
        best=scores.topk(3).indices.tolist()
        forecasts.append(dict(layer=l,key=key,mode=mode,first=WORDS[best[0]],second=WORDS[best[1]],
                              third=WORDS[best[2]],p_sc=float(probs[3423]),p_url=float(probs[1050]),
                              gap=float(scores[3423]-scores[1050])))
    save('tail-readout.csv',forecasts)
if __name__=='__main__':
    main()
