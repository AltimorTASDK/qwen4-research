"""Compare direct reads of earlier lines, by layer/head and query."""
import torch
from attention import QUERIES, QSA, CACHE
from readouts import TARGETS, TRACE, line, lineno, text, save

SPANS = {str(l):line(l) for l in [199,260,620,926,930,977,987,1103,1107,1254,1255,1257,1290,1503]}
SPANS.update({
    "1103-policy":(21960,line(1103)[1]),
    "1107-prefix-1":(22026,22030), "1107-prefix-2":(22042,22046), "1107-anywhere":(22052,22072),
    "1257-flat":(24287,24288), "1257-start":(24288,24289), "1257-data":(24290,24292),
    "1290-js":(24704,24722), "1290-exception":(24722,24743), "1290-prefix":(24739,24743),
    "1290-fix":(24743,24812), "1290-flat":(24752,24753),
    "1290-final":(24785,24812), "draft1":(line(1248)[0],line(1262)[1]),
    "draft2":(line(1497)[0],line(1504)[1])
})


def collect():
    records, peaks, updates = [],[],[]
    for l in QSA:
        out = torch.load(CACHE / f"qsa{l}.pt", weights_only=True, mmap=True)
        assert out["queries"].tolist()==QUERIES
        probs,keys,sig = out["p"],out["indices"],out["value"]
        raw = probs*sig
        baseline = raw.sum(-1)
        for name,(a,b) in SPANS.items():
            mask = ((keys>=a)&(keys<b))[:,None]
            mass = (probs*mask).sum(-1)
            direct = (raw*mask).sum(-1)
            # Difference with these edges masked and remaining probabilities renormalized.
            diff = (direct-mass*baseline)/(1-mass).clamp_min(1e-7)
            for j,q in enumerate(QUERIES):
                if q < b:
                    continue
                k = int(mass[j].argmax())
                m = float(mass[j,k])
                t = int(keys[j,(probs[j,k]*mask[j,0]).argmax()]) if m>0 else None
                records.append(dict(query=q,layer=l,source=name,mean_mass=float(mass[j].mean()),
                                    max_mass=m,head=k,token=t,piece=text(t,t+1) if t else "",
                                    raw_gap=float(direct[j].sum()) if l<39 else "",
                                    masked_gap_delta=float(diff[j].sum()) if l<39 else ""))
        for q in TARGETS:
            j = QUERIES.index(q)
            for k in range(16):
                v = int(keys[j,probs[j,k].argmax()])
                peaks.append(dict(query=q,layer=l,head=k,top_position=v,top_line=lineno(v),
                                  piece=text(v,v+1),weight=float(probs[j,k].max()),
                                  write_gap=float(baseline[j,k]) if l<39 else "",
                                  context=text(max(0,v-5),min(q+1,v+6)).replace("\n"," ")))
            if l<39:
                updates.append(dict(query=q,layer=l,write_gap=float(baseline[j].sum())))
    save("sources.csv",records)
    save("heads.csv",peaks)
    save("writes.csv",updates)


if __name__=="__main__":
    collect()
