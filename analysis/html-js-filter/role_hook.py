"""Single-GPU SGLang instrumentation for teacher-forced code-role decisions."""

import importlib.util
import json
import os
from functools import partial
from pathlib import Path

import torch

ROOT = Path("/root/scan")
JOB = ROOT / "request.json"
DIR = Path("/dev/shm/scan")
HEAD = CFG = REF = CACHE = None


def head(model):
    global HEAD
    HEAD = model.lm_head.weight[:248320]


def init(model):
    global CFG, REF, CACHE
    CFG = json.loads(JOB.read_text()) if JOB.exists() else None
    REF = CACHE = None
    if CFG is None:
        return
    dev = HEAD.device
    mode = CFG.get("mode", "plain")
    if mode == "save":
        # Last 12 positions always align in each single-word counterfactual.
        CACHE = dict(
            att=torch.empty(40, 12, 4096, dtype=torch.bfloat16, device=dev),
            q=torch.empty(10, 12, 16, 512, dtype=torch.bfloat16, device=dev),
            x=torch.empty(10, 4, 2048, dtype=torch.bfloat16, device=dev),
            h=torch.empty(40, 4, 4, 2048, dtype=torch.bfloat16, device=dev),
            edge=torch.empty(10, 4, 16, CFG["n"], dtype=torch.float32, device=dev),
        )
        CFG["check"] = set()
    elif mode != "plain":
        target = "q" if mode in ("q", "gate", "qgate") else "att"
        if "vector" in CFG:
            REF = torch.load(DIR / CFG["vector"], weights_only=True, map_location="cpu").to(dev)
        else:
            REF = torch.load(
                DIR / ("d" + str(CFG["donor"]) + ".pt"), weights_only=True, map_location="cpu"
            )[target].to(dev)
    if hasattr(model, "_role_hooks"):
        return
    handles = []
    for i, block in enumerate(model.layers):
        proj = "o_proj" if i % 4 == 3 else "out_proj"
        matches = [m for k, m in block.named_modules() if k.split(".")[-1] == proj]
        assert len(matches) == 1, (i, list(k for k, _ in block.named_modules()))
        handles.append(matches[0].register_forward_pre_hook(partial(patch_output, i)))
        if i % 4 == 3:
            handles.append(block.qkv_proj.register_forward_hook(partial(patch_query, i)))
    model._role_hooks = handles


def pre(i, states):
    if CACHE is not None:
        CACHE["h"][i] = states[-4:].reshape(4, -1, 2048)
        CFG["check"].add(("h", i))


def capture(layer, q, k):
    if CACHE is None:
        return
    i = layer.layer_id
    n = CFG["n"]
    q = q.reshape(n, 16, 256)[-4:].float()
    k = k.reshape(n, 2, 256).float().repeat_interleave(8, 1)
    CACHE["edge"][i // 4] = torch.einsum("qhd,khd->qhk", q, k) / 16
    CFG["check"].add(("edge", i))


def replace(i, values, slot):
    # Projected query+gate or gated values, grouped by head.
    width = values.shape[-1]
    a, b = CFG.get("range", [-1, 0])
    assert -12 <= a < b <= 0
    span = slice(a, b or None)
    heads = CFG.get("heads")
    hs = slice(None) if heads is None else heads
    part = {"q": slice(0, 256), "gate": slice(256, 512)}.get(CFG["mode"], slice(None))
    z = values.clone()
    donor = (
        REF[slot, span, hs, part]
        if width == 512
        else REF[slot, span].reshape(b - a, *z.shape[1:])[:, hs, part]
    )
    if "vector" in CFG:
        donor = z[span, hs, part] + CFG["scale"] * donor
    z[span, hs, part] = donor.to(z.dtype)
    return z


def patch_output(i, module, args):
    if CFG is None:
        return
    x = args[0]
    if CACHE is not None:
        assert x.shape == (CFG["n"], 4096), x.shape
        CACHE["att"][i] = x[-12:]
        CFG["check"].add(("att", i))
    if CFG["mode"] == "att" and i in CFG["layers"]:
        return (replace(i, x.view(len(x), -1, 256 if i % 4 == 3 else 128), i).reshape_as(x), *args[1:])


def patch_query(i, module, args, output):
    if CFG is None:
        return
    x = output[0] if isinstance(output, tuple) else output
    if CACHE is not None:
        CACHE["x"][i // 4] = args[0][-4:]
        CACHE["q"][i // 4] = x[-12:, :8192].view(12, 16, 512)
        CFG["check"].add(("q", i))
    if CFG["mode"] in ("q", "gate", "qgate") and i in CFG["layers"]:
        z = x.clone()
        z[:, :8192] = replace(i, x[:, :8192].view(-1, 16, 512), i // 4).reshape(len(x), 8192)
        return (z, *output[1:]) if isinstance(output, tuple) else z


def record(hidden):
    if CFG is None:
        return
    if CACHE is not None:
        assert len(CFG["check"]) == 100, CFG["check"]
        torch.save({k: v.cpu() for k, v in CACHE.items()}, DIR / ("d" + str(CFG["id"]) + ".pt"))
    logits = (hidden[-1:] @ HEAD.T)[0].float()
    lp = logits.log_softmax(0)
    values = torch.cat([logits[CFG["names"]], lp[CFG["names"]].exp(), logits.argmax().float().view(1)])
    (ROOT / "decision.json").write_text(json.dumps(values.tolist()))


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
            "                layer = self.layers[i]\n                if i + 1 < self.end_layer:",
            "pre(i,hidden_states)",
            16,
        ),
        (
            "        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)",
            "capture(self,q,k)",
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
            key, " " * indent + "import role_hook\n" + " " * indent + "role_hook." + what + "\n" + key
        )
    compile(src, str(path), "exec")
    path.write_text(src)
    print(path)


if __name__ == "__main__":
    install()
