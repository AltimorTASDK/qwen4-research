"""Carry each residual increment into downstream mixers with intervening writes frozen."""
from tail_sensitivity import (W, GROUP, T, PAIR, CACHE, MID, mix_float,
                              torch, decompose, save)


def main():
    features=torch.stack([W[GROUP[k]].float().mean(0) for k in ['again','recursive','prefix']]+[PAIR])
    saved,dx=torch.load(CACHE/'tail_edits.pt',weights_only=True)
    records=[]
    for dest in [16,18,24,27,35]:
        d=decompose(dest)
        inputs=[('baseline',0,torch.zeros_like(d['h']))]
        for l in [15,16,18,19,23,24]:
            if l>dest: continue
            src=decompose(l)
            attn=src['ai'][:,None]*src['a']
            inputs.append(('attn',l,-attn))
            for j in range(4):
                z=torch.zeros_like(attn)
                z[j]=-attn[j]
                inputs.append((f'attn_b{j}',l,z))
            if l<dest:
                inputs.extend([('moe',l,src['hm']-src['h1']),('block',l,src['h']-src['h1'])])
        for (l,c,s,i),ed in zip(saved,dx):
            if i==1 and (l<dest or (l==dest and s=='attn_direction')):
                inputs.append(('moe_fixed' if s=='moe' else s,l,ed))
        # Only the new mixture is recomputed. The destination attention update is fixed.
        x,_=mix_float(d['hm']+torch.stack([z for s,l,z in inputs]),f'layers.{dest}.mlp_hyper_connection')
        lens=(x@MID[dest].T)@features.T
        for (s,l,_),z in zip(inputs,lens):
            entry=dict(layer=dest,source=l,edit=s)
            for j,k in enumerate(['again','recursive','prefix','SC_minus_url']):
                entry[k]=float(z[j])
                entry[k+'_delta']=float(z[j]-lens[0,j])
            records.append(entry)
    save('tail-bridge.csv',records)

if __name__=='__main__':
    main()
