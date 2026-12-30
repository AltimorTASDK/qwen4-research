"""Read selected NVFP4 expert projections, without loading a running model."""
import json
import torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from weights import CACHE, fetch, weight
from tail_writes import decompose

LAYERS = [16,18,24]
HEADER = CACHE/'header3.json'
META = json.loads(HEADER.read_bytes())
BASE = HEADER.stat().st_size + 8
LEVELS = torch.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6])
def prefix(l):
    return f'model.language_model.layers.{l}.mlp.'

def gate(l):
    return weight(prefix(l)+'gate.weight').float()

def collect(request,shard=3):
    # Neighboring input/second scales and each layer's block scales are contiguous.
    header=CACHE/f'header{shard}.json'
    meta=META if shard==3 else json.loads(header.read_bytes())
    base=header.stat().st_size+8
    regions=[]
    for l,experts in request.items():
        for suffix in ['.input_scale','.weight_scale','.weight']:
            ids=sorted(experts,key=lambda j:meta[prefix(l)+f'experts.{j}.down_proj'+suffix]['data_offsets'][0])
            groups=[ids] if suffix!='.weight' else [[j] for j in ids]
            for group in groups:
                first=prefix(l)+f'experts.{group[0]}.down_proj'
                last=prefix(l)+f'experts.{group[-1]}.up_proj'
                a=meta[first+suffix]['data_offsets'][0]
                b=meta[last+('.weight_scale_2' if suffix=='.input_scale' else suffix)]['data_offsets'][1]
                assert 0 < b-a <= 51_000_000
                regions.append((a,b))
    def dl(ab):
        a,b=ab
        file=CACHE/(f'exp-{a}-{b}' if shard==3 else f'exp{shard}-{a}-{b}')
        if not file.exists() or file.stat().st_size!=b-a:
            file.write_bytes(fetch(shard,base+a,base+b))
        return (a,b,file)
    with ThreadPoolExecutor(6) as pool:
        blobs=list(pool.map(dl,regions))
    def tensor(key):
        m=meta[key]
        start,end=m['data_offsets']
        a,b,path=next(row for row in blobs if row[0]<=start and row[1]>=end)
        dtype={'F32':torch.float32,'F8_E4M3':torch.float8_e4m3fn,'U8':torch.uint8}[m['dtype']]
        with path.open('rb') as f:
            f.seek(start-a)
            data=bytearray(f.read(end-start))
        return torch.frombuffer(data,dtype=dtype).reshape(m['shape'])
    return tensor

def dequant(tensor,key):
    u=tensor(key+'.weight')
    unpacked=torch.stack([u&15,u>>4],-1).flatten(-2)
    scale=tensor(key+'.weight_scale').float()*tensor(key+'.weight_scale_2')
    return LEVELS[unpacked.long()]*scale.repeat_interleave(16,dim=-1)

def batch_expert(l,inputs,indices,tensor):
    # Smooth local estimate. Activation quantization can be added as a cross-check.
    out=[]
    for i in indices:
        def mat(name):
            if i=='shared':
                return weight(prefix(l)+'shared_expert.'+name+'_proj.weight').float()
            return dequant(tensor,prefix(l)+f'experts.{i}.'+name+'_proj')
        act=F.silu(inputs @ mat('gate').T)*(inputs @ mat('up').T)
        out.append(act @ mat('down').T)
    return torch.stack(out,dim=1)

def router(l,x):
    logits=x@gate(l).T
    chosen=logits.topk(8)
    r=torch.zeros_like(logits).scatter(1,chosen.indices,chosen.values.softmax(1))
    shared=(x@weight(prefix(l)+'shared_expert_gate.weight').float().T).sigmoid()
    return r,shared

def initial():
    return {l: (gate(l)@decompose(l)['x']).topk(12).indices.tolist() for l in LAYERS}

if __name__=='__main__':
    request=initial()
    tensor=collect(request)
    for l,ids in request.items():
        obj=decompose(l)
        x=obj['x'][None]
        out=batch_expert(l,x,ids+['shared'],tensor)[0]
        r,s=router(l,x)
        m=r[:,ids]@out[:-1]+s*out[-1]
        target=obj['m']
        print(l,ids[:8],float(F.cosine_similarity(m,target[None])),float((m-target).norm()/target.norm()),float(m.norm()/target.norm()),flush=True)
