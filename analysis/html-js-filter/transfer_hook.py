"""Instrument a private disposable SGLang installation. No edits to checkpoint files."""

import importlib.util
import os
from pathlib import Path


def capture(streams, positions):
    import torch

    target = Path("/dev/shm/scan/current.tmp")
    if not target.exists():
        return
    p = positions.view(-1).cpu()
    values = (
        streams.reshape(-1, 8192).to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.int16)
    )
    start = int(p[0])
    assert values.shape[0] == len(p) and int(p[-1]) == start + len(p) - 1
    with target.open("r+b") as f:
        f.seek(start * 16384)
        f.write(values.numpy().tobytes())


last = 0
original = None


def intervention(model):
    """Apply a rank-one delta to Q in RAM only during a separate verification pass."""
    global last, original
    control = Path("/root/scan/probe.txt")
    scale = int(control.read_text()) if control.exists() else 0
    if last == scale:
        return
    import json

    import torch
    from safetensors import safe_open

    mod = model.layers[39]
    dest = mod.qkv_proj.weight.data[:8192].view(16, 512, 2048)[:, :256]
    if original is None:
        name = "model.language_model.layers.39.self_attn.q_proj.weight"
        folder = Path("/root/model")
        index = json.loads((folder / "model.safetensors.index.json").read_bytes())
        with safe_open(folder / index["weight_map"][name], framework="pt", device="cpu") as f:
            check = f.get_tensor(name).view(16, 512, 2048)[:, :256]
            assert torch.equal(check, dest.cpu()), "unexpected Q packing"
        original = dest.clone()
    p = torch.load("/root/scan/address-main-39.pt", map_location="cpu", weights_only=True)
    heads = torch.tensor([0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0], device="cpu")
    edit = p["write"]["fixed"] * heads[:, None]
    dest.copy_((original.cpu().float() + scale * edit[:, :, None] * p["read"]).to(dest.dtype))
    last = scale
    print("Q39 scale", scale, flush=True)


def install():
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1"
    target = Path(importlib.util.find_spec("sglang").origin).parent / "srt/models/qwen4_exp.py"
    text = target.read_text()
    anchor = "                layer = self.layers[i]\n                if i + 1 < self.end_layer:"
    assert text.count(anchor) == 1
    text = text.replace(
        anchor,
        """                if i==39 and __import__('os').path.exists('/root/scan/probe.txt'):
                    for ix in (27613,27642,27760):
                        if int(forward_batch.positions[0])<=ix<=int(forward_batch.positions[-1]):
                            torch.save(hidden_states[ix-int(forward_batch.positions[0])].reshape(4,2048).detach().cpu().clone(), f'/root/scan/row-{ix}.pt')
"""
        + anchor,
    )
    old = "        hc_hidden_states = hidden_states\n        hidden_states = residual_batch.final_norm("
    assert text.count(old) == 1
    text = text.replace(
        old,
        "        import transfer_hook\n        transfer_hook.capture(hidden_states, forward_batch.positions)\n"
        + old,
    )
    old = "        aux_hidden_states = AuxHiddenStateList()\n        prepared_norm = None"
    assert text.count(old) == 1
    text = text.replace(
        old, "        import transfer_hook\n        transfer_hook.intervention(self)\n" + old
    )
    compile(text, str(target), "exec")
    assert not target.with_suffix(".py.original").exists()
    target.with_suffix(".py.original").write_bytes(target.read_bytes())
    target.write_text(text)
    print(target)


if __name__ == "__main__":
    install()
