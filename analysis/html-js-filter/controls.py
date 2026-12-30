"""Read comparison positions, including the point before Python chooses the receiver."""
import json
import torch
from weights import weight
from readouts import TRACE, WORDS, START, CONTAINS, TARGETS, lineno, maps, rows, save, text

checks = [6974,14397,16170,15447,24207,24256,24278,24287,27632,27673,27741,27747,
          33083,65546,128786,156089]
selected = [7, 12, 14, 18, 21, 23, 24, 25, 26, 27, 35, 38]
rs = maps()
mx = [rows(f"model.layers.{l}.output",checks)[:,0] @ rs[l].T for l in selected]
before = [24285,24286,24287,24288,24289,24737,24738,27671,27672,27673,27674,27675,27737,27738,27739,27740,27747,27750,27759,27760]
mx.append(rows("model.final_norm.output",before))
vectors = torch.cat(mx)
scores = torch.cat([vectors @ part.float().T for part in weight("lm_head.weight").split(8192)], dim=1)
results = []
for ix, logits in enumerate(scores):
    l, rem = divmod(ix, len(checks))
    final = ix>=len(selected)*len(checks)
    t = before[ix-len(selected)*len(checks)] if final else checks[rem]
    probs = logits.softmax(0) if final else None
    ids = logits.topk(8).indices.tolist()
    row = dict(line=lineno(t), token=t, context=text(t-2,t+1).replace("\n","\\n"),
               layer="head" if final else selected[l], actual_next=text(t+1,t+2),
               start_rank=int((logits>logits[START]).sum())+1, contains_rank=int((logits>logits[CONTAINS]).sum())+1,
               gap=float(logits[START]-logits[CONTAINS]), top8=json.dumps([WORDS[i] for i in ids],ensure_ascii=False),
               probabilities=json.dumps([float(probs[i]) for i in ids]) if final else "",
               url_probability=float(probs[WORDS.index("url")]) if final else "")
    results.append(row)
    if final:
        print(t, ' '.join(f"{WORDS[i]!r} {float(probs[i]):.5f}" for i in ids[:4]))
    elif selected[l]==18:
        print(t, row['context'],row['actual_next'],row['start_rank'],row['contains_rank'],row['top8'][:55])
save("controls.csv",results)
