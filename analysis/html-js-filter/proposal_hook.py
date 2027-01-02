"""Capture/replace sequence mixer inputs, raw Q/K/V and gated readouts on the isolated server."""

import importlib.util
import json
import os
from functools import partial
from pathlib import Path

import torch

ROOT = Path("/root/scan")
JOB = ROOT / "proposal.json"
HEAD = CFG = STORE = None
REF = {}


def head(model):
    global HEAD
    HEAD = model.lm_head.weight[:248320]


def init(model):
    global CFG, STORE
    CFG = json.loads(JOB.read_bytes()) if JOB.exists() else None
    STORE = None
    if CFG is None:
        return
    if "save" in CFG:
        n = CFG["n"]

        def new(*shape):
            return torch.empty(*shape, dtype=torch.bfloat16, device=HEAD.device)

        STORE = dict(x=new(40, n, 2048), att=new(40, n, 4096), raw=new(10, n, 9216))
        CFG["check"] = set()
    if hasattr(model, "_proposal"):
        return
    handles = []
    for i, block in enumerate(model.layers):
        block._proposal_index = i
        proj = "o_proj" if i % 4 == 3 else "out_proj"
        hits = [m for k, m in block.named_modules() if k.split(".")[-1] == proj]
        assert len(hits) == 1
        handles.append(hits[0].register_forward_pre_hook(partial(output, i)))
        if i % 4 == 3:
            handles.append(block.qkv_proj.register_forward_hook(partial(qkv, i)))
    model._proposal = handles


def patch(i, x, key):
    if CFG is None:
        return x
    if STORE is not None:
        slot = i // 4 if key == "raw" else i
        assert STORE[key][slot].shape == x.shape, (key, i, x.shape)
        STORE[key][slot].copy_(x)
        CFG["check"].add((i, key))
        return x
    if "side" not in CFG:
        return x
    side = CFG["side"]
    mode = CFG["mode"]
    span = CFG["source"]
    active = i in CFG["layers"] and span
    clamp = CFG["clamp"]
    if key == "x":
        if not clamp and not (active and mode == "input") and not CFG.get("pins"):
            return x
        z = x.clone()

        def hold():
            if clamp:
                u = slice(*clamp)
                z[u] = REF[side][key][i, u]

        if not CFG.get("block"):
            hold()
        if active and mode == "input":
            u = slice(*span)
            z[u] = REF[1 - side][key][i, u]
        if CFG.get("block"):
            hold()
        for a, b, d, ls in CFG.get("pins", []):
            if not ls or i in ls:
                if d == -1:
                    z[a:b] = x[a:b]
                else:
                    z[a:b] = REF[d][key][i, a:b]
        return z
    if not active:
        return x
    h = CFG.get("heads") or slice(None)
    u = slice(*span)
    if key == "att" and mode == "output":
        dim = 256 if i % 4 == 3 else 128
        z = x.clone()
        view = z.view(len(z), -1, dim)
        view[u, h] = REF[1 - side][key][i].view_as(view)[u, h]
        return z
    if key == "raw" and mode in ("query", "gate", "qgate", "k", "v", "kv"):
        z = x.clone()
        r = REF[1 - side][key][i // 4]
        if mode in ("query", "gate", "qgate"):
            part = {"query": slice(0, 256), "gate": slice(256, 512), "qgate": slice(None)}[mode]
            z[:, :8192].view(-1, 16, 512)[u, h, part] = r[:, :8192].view(-1, 16, 512)[u, h, part]
        else:
            part = {"k": slice(8192, 8704), "v": slice(8704, 9216), "kv": slice(8192, 9216)}[mode]
            z[u, part] = r[u, part]
        return z
    return x


def output(i, module, args):
    x = args[0]
    z = patch(i, x, "att")
    if CFG and "side" in CFG and "restore" in CFG:
        for layers, a, b, heads, d in CFG["restore"]:
            if i not in layers:
                continue
            dim = 256 if i % 4 == 3 else 128
            z = z.clone()
            h = heads or slice(None)
            z.view(len(x), -1, dim)[a:b, h] = REF[d]["att"][i].view(len(x), -1, dim)[a:b, h]
    if x is not z:
        return (z, *args[1:])


def qkv(i, module, args, out):
    x = out[0] if isinstance(out, tuple) else out
    z = patch(i, x, "raw")
    if z is not x:
        return (z, *out[1:]) if isinstance(out, tuple) else z


def attention(i, q, k):
    if STORE is None or "snap" not in CFG:
        return
    n = CFG["n"]
    t = CFG["q"]
    pos = [t - 1, t, n - 1]
    q = q.reshape(n, 16, 256)[pos].float()
    k = k.reshape(n, 2, 256).repeat_interleave(8, 1).float()
    z = torch.einsum("thd,khd->thk", q, k) / 16
    z = z.masked_fill(
        torch.arange(n, device=k.device)[None, None, :]
        > torch.tensor(pos, device=k.device)[:, None, None],
        -torch.inf,
    )
    if "edges" not in STORE:
        STORE["edges"] = torch.empty(10, 3, 16, n, device=k.device)
    STORE["edges"][i // 4] = z.softmax(-1)


def record(hidden):
    if CFG is None:
        return
    if STORE is not None:
        assert len(CFG["check"]) == 90, len(CFG["check"])
        REF[CFG["save"]] = STORE
        if "snap" in CFG:
            torch.save(
                {k: v.cpu() for k, v in STORE.items() if k == "edges"}, ROOT / (CFG["snap"] + ".pt")
            )
    q = CFG["q"]
    ids = CFG["names"]
    assert hidden.shape == (CFG["n"], 2048)
    # Keep the same final-token projection shape for every margin.
    z = torch.cat([(hidden[t : t + 1] @ HEAD.T).float() for t in (q - 1, q, len(hidden) - 1)])
    p = z.softmax(-1)
    a, b, c, d, e, f = ids[:6]
    scores = torch.stack(
        [
            z[1, a] - z[1, b],
            z[2, c] - z[2, d],
            z[0, e] - z[0, f],
            p[1, a],
            p[1, b],
            p[2, c],
            p[2, d],
            p[0, e],
            z[1].argmax().float(),
            z[2].argmax().float(),
            z[0].argmax().float(),
        ]
    )
    names = "gap stop pre ph pr ps pc pu next_name next_end next_pre".split()
    row = dict(zip(names, scores.tolist()))
    if len(ids) > 6:
        row.update(
            match_gap=float(z[1, a] - z[1, ids[6]]),
            search_gap=float(z[1, a] - z[1, ids[7]]),
            match_minus_search=float(z[1, ids[6]] - z[1, ids[7]]),
        )
    (ROOT / "scores.json").write_text(json.dumps(row))


def install():
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1"
    path = Path(importlib.util.find_spec("sglang").origin).parent / "srt/models/qwen4_exp.py"
    backup = path.with_suffix(".py.original")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    src = backup.read_text()
    for key, what, indent in [
        ("        output = super().forward(\n            input_ids=input_ids,", "head(self)", 8),
        (
            "        aux_hidden_states = AuxHiddenStateList()\n        prepared_norm = None",
            "init(self)",
            8,
        ),
        (
            "        if shards_rows:\n            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)",
            "record(hidden_states)",
            8,
        ),
    ]:
        assert src.count(key) == 1
        src = src.replace(
            key,
            " " * indent
            + "import proposal_hook\n"
            + " " * indent
            + "proposal_hook."
            + what
            + "\n"
            + key,
        )
    key = "        hidden_states = self._prepare_attn_stage("
    assert src.count(key) == 2
    for i in [src.rindex(key), src.index(key)]:
        j = src.index("\n        )", i) + len("\n        )")
        src = (
            src[:j]
            + "\n        import proposal_hook\n        if proposal_hook.CFG is not None:\n            hidden_states = proposal_hook.patch(self._proposal_index,hidden_states,'x')"
            + src[j:]
        )
    key = "        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)"
    assert src.count(key) == 1
    src = src.replace(
        key, "        import proposal_hook\n        proposal_hook.attention(self.layer_id,q,k)\n" + key
    )
    compile(src, str(path), "exec")
    path.write_text(src)
    print(path)


if __name__ == "__main__":
    install()
