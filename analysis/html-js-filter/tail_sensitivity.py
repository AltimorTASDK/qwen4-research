"""Local sensitivity of recorded experts and later read queries to selected directions.

Everything outside the stated path is held at replay values, including the set
of selected sparse keys, contents of the cache and all other residual updates.
"""
import torch
import torch.nn.functional as F
from tail_experts import LAYERS, initial, collect, batch_expert, router
from tail_lens import INDEX, GROUP, W, MID, R, TRACE, rows, save, T, decompose
from attention import mix, weight, bf, rope, CACHE

PAIR=W[3423].float()-W[1050].float()
CHECKS=[27641,27656]
def unit(x):
    return F.normalize(x,dim=-1)
def mix_float(x,prefix):
    def w(name):
        return weight("model.language_model."+prefix+"."+name+".weight").float()
    norm=x*(x.square().mean(-1,keepdim=True)+1e-6).rsqrt()
    norm=(norm*(1+w('hc_norm').view(4,-1))).flatten(-2)
    gate=(F.silu(norm@w('input_mix_weight_down').T/4)@w('input_mix_weight_up').T).sigmoid()
    mixed=(gate*norm).view(*x.shape).mean(-2)
    if prefix=='hyper_connection_mixer':
        return mixed,None
    return mixed,2*(norm@w('block_inject_weight').T/4).sigmoid()

def features(l):
    cue='prefix' if l==24 else 'again'
    group=GROUP[cue]
    v=W[group].float().mean(0)
    return cue,unit(v @ MID[l]),unit(v @ R[l])

def local_mlp():
    request=initial()
    tensor=collect(request)
    meta=[]
    changes=[]
    diag=[]
    for l in LAYERS:
        d=decompose(l)
        x=d['x']
        cue,d_in,d_out=features(l)
        earlier=rows(f'model.layers.{l}.mlp.input',CHECKS).mean(0)
        delta=((x-earlier)@d_in)*d_in
        # Keep the same perturbation norm for isotropic random controls.
        g=torch.Generator().manual_seed(701+l)
        rand=unit(torch.randn(64,len(x),generator=g))*delta.norm()
        all_x=x-torch.cat([torch.zeros_like(delta)[None],delta[None],rand])
        r,s=router(l,all_x)
        indices=request[l]
        expert=batch_expert(l,all_x,indices+['shared'],tensor)
        # Hold routing fixed for a smooth local estimate. Evaluate softmax and
        # top-8 changes separately if the replacement set is available.
        blend=torch.cat((r[:,indices],s),1)
        pred=(expert*blend[:1,:,None]).sum(1)
        base=pred[0]
        edits=pred-base
        change=(edits[:,:,None]*d['mi'][None,None,:]).transpose(1,2)
        for i in range(len(change)):
            changes.append(change[i])
            meta.append((l,cue,'moe',i))
        assert float(r[1,indices].sum())>.9999
        rerouted=(expert[1]*blend[1,:,None]).sum(0)
        changes.append((rerouted-base)[None]*d['mi'][:,None])
        meta.append((l,cue,'moe_reroute',1))
        q=((d['a']@d_in)*d_in)
        for label,remove in [
                ('attn_direction',q[None]*d['ai'][:,None]),
                ('attn_entire',d['a'][None]*d['ai'][:,None]),
                ('moe_entire',d['h1']-d['hm']),
                ('output_direction',((d['h1']-d['h'])@d_out)[:,None]*d_out)]:
            changes.append(-remove)
            meta.append((l,cue,label,1))
        if l==24:
            targeted=torch.zeros_like(d['h1'])
            targeted[2]=((d['h1'][2]-d['h'][2])@d_out)*d_out
            changes.append(-targeted)
            meta.append((l,cue,'output_direction_stream2',1))
        cos=float(F.cosine_similarity(base,d['m'],dim=0))
        def row(label,z):
            return dict(layer=l,test=label,relative_dx=float(delta.norm()/x.norm()),
                        predicted_moe_cos=cos,predicted_moe_error=float((base-d['m']).norm()/d['m'].norm()),
                        router_changes=int(((r[0]>0)&(r[1]==0)).sum()),
                        relative_write=float(z.norm()/d['m'].norm()),moe_r_out_delta=float(z@R[l].T@PAIR),
                        cue_output_delta=float(z@d_out))
        diag.append(row('fixed',edits[1]))
        diag.append(row('reroute',rerouted-base))
        print(diag[-1],flush=True)
    save('tail-expert-check.csv',diag)
    torch.save((meta,torch.stack(changes)),CACHE/'tail_edits.pt')

def load_values(l):
    d=decompose(l)
    ids=d['keys']
    # Gather only keys selected for this query from the archived inputs.
    path=CACHE/f'keyrows{l}.pt'
    if path.exists():
        x=torch.load(path,weights_only=True)
    else:
        x=TRACE.read_site(f'model.layers.{l}.self_attn.input',0,T+1)[0,ids].float()
        torch.save(x,path)
    def w(k):
        return weight(f'model.language_model.layers.{l}.self_attn.{k}.weight').float()
    from attention import rms
    k=rope(rms(bf(x@w('k_proj').T).view(-1,2,256),w('k_norm')),ids)
    v=bf(x@w('v_proj').T).view(-1,2,256)
    return d,k,v,w

def later_query(l,changes):
    d,k,v,w=load_values(l)
    h=d['h']
    base=d['probs']
    prefix=f'layers.{l}.attn_hyper_connection'
    x,inj=mix_float(h[None]+changes,prefix)
    q,g=(x@w('q_proj').T).view(-1,16,512).chunk(2,-1)
    q=q*(q.square().mean(-1,keepdim=True)+1e-6).rsqrt()*(1+w('q_norm'))
    q=rope(q,torch.full((len(x),),T))
    ps=[]
    writes=[]
    for j in range(2):
        S=slice(j*8,j*8+8)
        # Anchor to reconstructed attention logits and recompute changes only.
        scores=((q[:,S]-q[:1,S])@k[:,j].T)/16
        p=(base[S].log()+scores).softmax(-1)
        ps.append(p)
        writes.append((p@v[:,j])*g[:,S].sigmoid())
    write=torch.cat(writes,1).flatten(1)@w('o_proj').T
    added=inj[:,:,None]*write[:,None]
    p=torch.cat(ps,1)
    def mass(token):
        return p[:,:,d['keys']==token].sum(-1).mean(1)
    return added-added[0],mass(27642),mass(27613),mass(27657)

def measure():
    meta,edits=torch.load(CACHE/'tail_edits.pt',weights_only=True)
    final=rows("model.layers.39.output",[T])[0]
    def gap(z):
        return mix_float(final+z,'hyper_connection_mixer')[0]@PAIR
    ref=gap(torch.zeros_like(final))
    print('baseline',float(ref))
    records=[dict(layer=l,cue=c,source=s,trial=i,direct_delta=float(v)) for (l,c,s,i),v in zip(meta,gap(edits)-ref)]
    total=edits.clone()
    for l in [27,31,35,39]:
        added,sc,url,second=later_query(l,edits)
        total+=added
        movement=gap(added)-ref
        for i,row in enumerate(records):
            row[f'L{l}_gap']=float(movement[i])
            row[f'L{l}_SC_read']=float(sc[i])
            row[f'L{l}_url_read']=float(url[i])
            row[f'L{l}_otherSC_read']=float(second[i])
    for v,row in zip(gap(total)-ref,records):
        row['with_late_reads_delta']=float(v)
    save('tail-sensitivity.csv',records)

if __name__=='__main__':
    local_mlp()
    measure()
