"""Score each eligible operator from a rolling prefill, then apply the original rule."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from transfer_prefill import RAM


def project(x):
    if x.is_cuda:
        return torch.mm(x.bfloat16(), m.HEAD.T, out_dtype=torch.float32)
    return torch.cat([x @ v.float().T for v in m.HEAD.split(16384)], 1)


def rollout(h, ids, buf, ts, d, block=None):
    ix = ts - d + 1
    z = h[ix]
    past = []
    ans = []
    for i in range(d):
        j = ix + i
        known = ids[j + 1] if i + 1 < d else torch.full_like(ix, 696)
        z, out, _, keys, p = m.draft_step(z, j, known, buf, past, block=block)
        probs = project(out).softmax(-1)
        ans.append(probs.argmax(-1))
    return torch.stack(ans, 1), keys, p.mean(1), probs.amax(1)


def score(job, file):
    a, b = job["lo"], job["hi"]
    row = json.loads(Path(f"transfer/{job['id']}.json").read_text())
    ids = np.load(f"transfer/{job['id']}.npy").tolist()
    lines = dict(zip(row["ops"], row["lines"]))
    eligible = [i - a for i in row["sites"] if job["first"] <= i < b]
    assert len(eligible) == job["count"]
    h = torch.from_file(str(file), size=(b - a) * 8192, dtype=torch.bfloat16, device="cpu").view(
        -1, 4, 2048
    )
    candidates = []
    for r in range(0, len(eligible), 256):
        subset = eligible[r : r + 256]
        z = m.main_mix(h[subset].to(m.HEAD.device).float(), "hyper_connection_mixer")
        winners = project(z).argmax(1).tolist()
        candidates.extend(i for i, x in zip(subset, winners) if x == 696)
    if not candidates:
        return []
    n = max(candidates) + 1
    toks = torch.tensor(ids[a : a + n] + [696])
    pieces = []
    for r in range(0, n, 2048):
        stop = min(n, r + 2048)
        x = m.mix(
            m.fuse(h[r:stop].to(m.HEAD.device).float(), toks[r + 1 : stop + 1]),
            "layers.0.attn_hyper_connection",
        )[0]
        pieces.append([v.bfloat16() for v in m.kv(x, torch.arange(r, stop))])
    k, v, ik = [torch.cat(v) for v in zip(*pieces)]
    del pieces
    pool = m.pool(ik[: n // 4 * 4].float().view(-1, 4, 128), torch.arange(0, n // 4 * 4, 4))
    buf = k, v, ik, pool

    # Keep a sparse set of start states on GPU.
    class Starts:
        def __getitem__(self, ix):
            return h[ix.tolist()].to(m.HEAD.device).float()

    starts = Starts()
    records = []
    for r in range(0, len(candidates), 12):
        ts = torch.tensor(candidates[r : r + 12])
        late, keys, p, lprob = rollout(starts, toks, buf, ts, 1)
        late = late[:, 0].tolist()
        early3 = rollout(starts, toks, buf, ts, 3)[0].tolist()
        early4 = rollout(starts, toks, buf, ts, 4)[0].tolist()
        for j, t in enumerate(ts.tolist()):
            q = a + t
            e, f = early3[j], early4[j]
            aligned = e[:-1] == [ids[q], 696] and f[:-1] == [ids[q - 1], ids[q], 696]
            assert e[:-1] == [ids[q], 696] or not aligned
            first = words[e[-1]].casefold()
            last = words[late[j]]
            conflict = (
                aligned and bool(first) and first == words[f[-1]].casefold() and first != last.casefold()
            )
            names = (
                sorted(
                    {
                        name
                        for pos, name in row["defs"]
                        if pos <= q and name.casefold().startswith("_" + first)
                    }
                )
                if conflict
                else []
            )
            key = -1
            proposal = ""
            single = pair = ""
            bind = False
            mass = 0.0
            if conflict and last.isidentifier():
                if len(names) == 1 and any(
                    ids[u - 1] == 696 and ids[u - 2] == ids[q] and words[ids[u]] == last
                    for u in range(2, q + 1)
                ):
                    proposal = names[0]
                matches = [
                    u
                    for u in keys[j].tolist()
                    if 1 <= u < t
                    and ids[a + u - 1] == ids[q]
                    and ids[a + u] == 696
                    and ids[a + u + 1] == late[j]
                ]
                if matches:
                    key = max(matches, key=lambda u: float(p[j, keys[j] == u].sum()))
                    mass = float(p[j, keys[j] == key].sum())
                    single, pair = [
                        words[int(rollout(starts, toks, buf, ts[j : j + 1], 1, mask)[0].item())]
                        for mask in ([key], [key, key + 1])
                    ]
                    bind = bool(
                        proposal
                        and single == pair
                        and single.casefold() == first
                        and proposal.startswith("_" + single)
                    )
            records.append(
                dict(
                    t=q,
                    line=lines[q],
                    op=words[ids[q]],
                    early3=words[e[-1]],
                    early4=words[f[-1]],
                    aligned=aligned,
                    late=last,
                    p=float(lprob[j]),
                    conflict=conflict,
                    names=names,
                    proposal=proposal,
                    key=key + a if key >= 0 else -1,
                    mass=mass,
                    single=single,
                    pair=pair,
                    bind=bind,
                )
            )
    return records


if __name__ == "__main__":
    torch.set_default_device("cuda")
    torch.set_num_threads(4)
    import portable as m

    words = json.loads(Path("transfer/vocab.json").read_bytes())
    Path("out").mkdir(exist_ok=True)
    for i, job in enumerate(json.loads(Path("jobs.json").read_text())):
        dest = Path(f"out/{i}.json")
        if dest.exists():
            continue
        f = RAM / f"{i}.bin"
        while not f.exists():
            time.sleep(1)
        t = time.time()
        rows = score(job, f)
        print(
            i,
            job["id"],
            len(rows),
            round(time.time() - t, 1),
            [r for r in rows if r["conflict"] or r["t"] == 27759],
            flush=True,
        )
        dest.with_suffix(".tmp").write_text(json.dumps(dict(job=job, rows=rows)))
        dest.with_suffix(".tmp").rename(dest)
        if i != 0:
            f.unlink()
