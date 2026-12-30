"""Use the viewer readouts and the matching write lenses separately."""
import json
import re
import bisect
import torch
from readouts import TRACE, WORDS, VOC, maps, rows, save, text, lineno
from tail_writes import decompose, T, LINEAR
from weights import QSA
from attention import mix

CUES={
    "again":["again","Again"," again"," Again","照样"],
    "recursive":[" recursion"," recursive"," recursively","recursive","Recursive","递归"],
    "prefix":[".startswith","startswith",".startsWith","开头"," prefix","Prefix"],
    "match":[".match",".search","match"," regex","Regex"],
    "scheme":["SC","HEME","SCHEME","scheme","Scheme","_SCHEME"],
    "url":["url","URL","_url","Url"],
}
INDEX={w:i for i,w in enumerate(WORDS)}
GROUP={key:[INDEX[w] for w in items if w in INDEX] for key,items in CUES.items()}
W=VOC.tensor("lm_head.weight")
R=maps()
MID=maps(True)
def feat(scores):
    out={}
    for k,ids in GROUP.items():
        out[k]=round(float(scores[ids].mean()),7)
        out[k+'_best']=int((scores>scores[ids].max()).sum())+1
    out['SC_minus_url']=round(float(scores[INDEX["SC"]]-scores[INDEX['url']]),7)
    for w in ['again','Again','照样','.startswith','startswith','开头',' recursive',' recursion','SC','url','.match','.search']:
        out[w.strip()+'_rank']=int((scores>scores[INDEX[w]]).sum())+1
    out['top10']=json.dumps([WORDS[j] for j in scores.topk(10).indices],ensure_ascii=False)
    return out

def project(items, dest):
    rows_out=[]
    for i in range(0,len(items),128):
        block=items[i:i+128]
        zs=torch.stack([z for _,z in block])
        scores=torch.cat([zs@w.float().T for w in W.split(16384)],1)
        for (m,_),s in zip(block,scores):
            rows_out.append({**m,**feat(s)})
    save(dest,rows_out)

def stages():
    items=[]
    for l in range(39):
        site=f'model.layers.{l}'
        def add(name,z):
            items.append((dict(layer=l,site=name),z))
        x=rows(site+'.mlp.input',[T])[0]
        add('mixed_input',MID[l]@x)
        h1=rows(site+'.output',[T])[0]
        for i in range(4):
            add(f'stream_{i}',R[l]@h1[i])
        if l in LINEAR+QSA:
            d=decompose(l)
            add('mixed_before_attention',MID[l]@d['x0'])
            add('mixed_change',MID[l]@(x-d['x0']))
            add('attention_write',MID[l]@d['a'])
            add('moe_write',R[l]@d['m'])
            if l in [15,16,18,19,23,24,25]:
                add('stream_2_before',R[l]@d['h'][2])
                add('stream_2_mid',R[l]@d['hm'][2])
    project(items,'tail-lens.csv')

def controls():
    # Compare all positions with the same two token IDs. Additional positions are
    # exploratory references, including actual recursive calls with different syntax.
    ids=TRACE.ids
    ts=[i for i in range(1,len(ids)) if ids[i-1]==413 and ids[i]==696]
    extra=[27613,27673,27747,27759,27761,27762,27763,27764,27765,27766,29255]
    for m in re.finditer(rb"= sanitize_text\((?:decoded|_decode_entities\(raw\)), depth ?\+ ?1\)",TRACE.text):
        extra.append(bisect.bisect_right(TRACE.offsets,m.start())-1)
    for m in re.finditer(rb"(?i)\b(?:recursive|recursion|recursively)\b",TRACE.text):
        p=bisect.bisect_right(TRACE.offsets,m.start())-1
        if p<30000:extra.append(p)
    qs=sorted(set(ts+extra))
    items=[]
    for l,site in [(16,'mixed_input'),(18,'mixed_input'),(24,'stream_2')]:
        for t in qs:
            if l==24:
                z=R[l]@rows(f'model.layers.{l}.output',[t])[0,2]
            else:
                z=MID[l]@rows(f'model.layers.{l}.mlp.input',[t])[0]
            # The subsequent name labels the recorded continuation, not an input.
            name=re.match(r'[_A-Za-z0-9]+',text(t,t+12).strip())
            tag=name[0] if name else ''
            prev=text(max(0,t-160),t)
            m=dict(token=t,line=lineno(t),layer=l,site=site,matched=int(t in ts),
                   name=tag,prior_same_name=int(bool(tag and tag in prev)),
                   context=text(t-3,t+12).replace('\n',' '))
            items.append((m,z))
    project(items,'tail-controls.csv')

if __name__=="__main__":
    print(GROUP,flush=True)
    stages()
    controls()
