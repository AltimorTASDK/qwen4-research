"""Install only in a disposable, single-stream, single-GPU copy of SGLang."""

import importlib.util
import json
import os
from pathlib import Path

ROOT = Path("/root/scan")
JOB = ROOT / "job.json"
HEAD = None
CFG = None
READOUT = None


def head(model):
    global HEAD
    HEAD = model.lm_head.weight[:248320]


def prepare(model):
    global CFG, READOUT
    CFG = json.loads(JOB.read_text()) if JOB.exists() else None
    READOUT = None
    block = model.layers[25]
    if not hasattr(block, "_feature_handle"):
        modules = [m for k, m in block.named_modules() if k.split(".")[-1] == "out_proj"]
        assert len(modules) == 1, list(n for n, _ in block.named_modules())
        block._feature_handle = modules[0].register_forward_pre_hook(change)


def change(layer, args):
    global READOUT
    if CFG is None:
        return
    x = args[0]
    i, j, t = CFG["positions"]
    assert x.shape == (t + 1, 4096), x.shape
    z = x.reshape(-1, 32, 128)
    READOUT = z[[i, j, t], 17].clone()
    mode = CFG["edit"]
    if mode == "base":
        return
    y = x.clone()
    flat = y.view(-1, 32, 128)
    if mode.startswith("head"):
        h = int(mode[4:])
        flat[[i, j], h] = flat[[j, i], h]
    else:
        for c in CFG["channels"]:
            flat[[i, j], 17, c] = flat[[j, i], 17, c]
    return (y, *args[1:])


def save_rows(hidden):
    if CFG is None:
        return
    import torch

    i, j, t = CFG["positions"]
    # The auxiliary step pairs these rows with the next name, name and underscore.
    torch.save(hidden[[i, j, t - 1]].reshape(3, 4, 2048).cpu(), ROOT / f"features-{CFG['key']}.pt")


def record(hidden):
    if CFG is None:
        return
    import torch

    assert READOUT is not None
    z = (hidden[-1:] @ HEAD.T)[0].float()
    lp = torch.log_softmax(z, 0)
    info = dict(
        logits=z[CFG["candidates"]].tolist(),
        probs=lp[CFG["candidates"]].exp().tolist(),
        winner=int(z.argmax()),
        features=READOUT.float().cpu().tolist() if CFG["edit"] == "base" else [],
    )
    (ROOT / "output.json").write_text(json.dumps(info))


def install():
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1"
    path = Path(importlib.util.find_spec("sglang").origin).parent / "srt/models/qwen4_exp.py"
    backup = path.with_suffix(".py.original")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    src = backup.read_text()
    for key, what in [
        ("        output = super().forward(\n            input_ids=input_ids,", "head(self)"),
        (
            "        aux_hidden_states = AuxHiddenStateList()\n        prepared_norm = None",
            "prepare(self)",
        ),
        (
            "        hc_hidden_states = hidden_states\n        hidden_states = residual_batch.final_norm(",
            "save_rows(hidden_states)",
        ),
        (
            "        if shards_rows:\n            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)",
            "record(hidden_states)",
        ),
    ]:
        assert src.count(key) == 1
        src = src.replace(key, "        import feature_hook\n        feature_hook." + what + "\n" + key)
    compile(src, str(path), "exec")
    path.write_text(src)
    print(path)


if __name__ == "__main__":
    install()
