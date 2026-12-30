"""Hold the first tokens constant while changing order, or change one identifier tag."""

import json
from pathlib import Path

import numpy as np
import requests
import torch

from transfer_prefill import RAM


def variants():
    ids = np.load("transfer/23.npy").tolist() + [696]
    assert ids[27641:27643] == ids[27656:27658] == [696, 3423]
    for rev in [False, True]:
        first, second = ids[27639:27654], ids[27654:27671]
        if rev:
            first, second = second, first
        for label in ["none", "first", "second", "both", "verbs"]:
            a, b = first.copy(), second.copy()
            if label in ["first", "both"]:
                a[3] = 44287
            if label in ["second", "both"]:
                b[3] = 44287
            if label == "verbs":
                f = next(i for i, t in enumerate(a) if t in (10749, 9012))
                g = next(i for i, t in enumerate(b) if t in (10749, 9012))
                a[f], b[g] = b[g], a[f]
            yield rev, label, ids[:27639] + a + b + ids[27671:], [27612, 27641, 27641 + len(a)]
    for n in [0, 8, 16]:
        spacer = [262, 653, 1137, 198]
        yield (
            False,
            "shift" + str(n * 4),
            ids[:27639] + spacer * n + ids[27639:27654] + spacer * (16 - n) + ids[27654:],
            [27612, 27641 + 4 * n, 27656 + 64],
        )


def collect(ids, slots):
    path = RAM / "current.tmp"
    with path.open("wb") as f:
        f.truncate(len(ids) * 16384)
    req = dict(
        input_ids=ids,
        sampling_params=dict(temperature=0, max_new_tokens=1),
        logprob_start_len=len(ids) - 1,
        return_logprob=True,
        top_logprobs_num=10,
    )
    result = requests.post("http://127.0.0.1:18243/generate", json=req, timeout=300)
    result.raise_for_status()
    top = result.json()["meta_info"]["output_top_logprobs"][0]
    raw = torch.from_file(str(path), size=len(ids) * 8192, dtype=torch.bfloat16, device="cpu").view(
        -1, 4, 2048
    )
    h = raw[:-1].cuda().float()
    del raw
    path.unlink()
    toks = torch.tensor(ids)
    pieces = []
    n = len(ids) - 1
    for start in range(0, n, 2048):
        stop = min(start + 2048, n)
        x = m.mix(m.fuse(h[start:stop], toks[start + 1 : stop + 1]), "layers.0.attn_hyper_connection")[0]
        pieces.append([v.bfloat16() for v in m.kv(x, torch.arange(start, stop))])
    k, v, ik = [torch.cat(v) for v in zip(*pieces)]
    pool = m.pool(ik[: n // 4 * 4].float().view(-1, 4, 128), torch.arange(0, n // 4 * 4, 4))
    buf = k, v, ik, pool
    out = []
    for depth in [1, 3]:
        z = h[n - depth : n - depth + 1]
        past = []
        generated = []
        for j in range(n - depth, n):
            z, y, _, keys, p = m.draft_step(z, torch.tensor([j]), toks[j + 1 : j + 2], buf, past)
            prob = torch.mm(y.bfloat16(), m.HEAD.T, out_dtype=torch.float32).softmax(1)[0]
            generated.append(int(prob.argmax()))
        mass = [float(p[0, :, keys[0] == s].sum(1).mean()) for s in slots]
        out.append(
            dict(
                depth=depth,
                aligned=generated[:-1] == ids[n - depth + 2 : n + 1],
                main=top,
                aux=generated[-1],
                mass=mass,
                probs=[float(prob[i]) for i in (1050, 3044, 3423, 44287)],
            )
        )
    return out


if __name__ == "__main__":
    torch.set_default_device("cuda")
    import portable as m

    assert not Path("probe.txt").exists() and not (RAM / "current.tmp").exists()
    with open("order.jsonl", "w") as f:
        for rev, label, ids, slots in variants():
            rows = collect(ids, slots)
            print(json.dumps(dict(reverse=rev, label=label, rows=rows)), file=f, flush=True)
            print(rev, label, rows[0]["mass"], rows[0]["aux"], flush=True)
