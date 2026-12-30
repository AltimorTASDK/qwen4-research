"""Fork a single-GPU SGLang prefill just before the last attention layer."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

HERE = Path("/root/scan")
STATE = HERE / "pair.json"
HEAD = None
WEIGHTS = {}
ACTIVE = None
READ = None


def begin(model):
    global HEAD
    HEAD = model.lm_head.weight[:248320]


def set_q(layer, scale):
    global ACTIVE, READ
    w = layer.qkv_proj.weight.data[:8192].view(16, 512, 2048)[:, :256]
    if not WEIGHTS:
        from safetensors import safe_open

        name = "model.language_model.layers.39.self_attn.q_proj.weight"
        model = Path("/root/model")
        index = json.loads((model / "model.safetensors.index.json").read_bytes())
        with safe_open(model / index["weight_map"][name], framework="pt", device="cpu") as f:
            original = f.get_tensor(name).view(16, 512, 2048)[:, :256]
            assert torch.equal(original, w.cpu())
        p = torch.load(HERE / "address-protected.pt", weights_only=True, map_location="cpu")
        READ = p["read"].to(w.device)
        heads = torch.tensor([0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0], device="cpu")
        write = heads[:, None] * p["write"]["fixed"]
        WEIGHTS[0] = w.clone()
        WEIGHTS[9] = (original.float() + 9 * write[:, :, None] * p["read"]).to(w)
        ACTIVE = 0
        print(
            "Q39 checked", float((WEIGHTS[9].float() - w.float()).norm() / w.float().norm()), flush=True
        )
    if ACTIVE != scale:
        w.copy_(WEIGHTS[scale])
        ACTIVE = scale


def prior(layer, h, prepared, batch):
    if not STATE.is_file():
        if ACTIVE:
            set_q(layer, 0)
        return None
    config = json.loads(STATE.read_bytes())
    set_q(layer, config.get("single", 0))
    if "single" in config:
        return None
    assert layer.ple is None and h.shape[-1] == 8192 and batch.residual_stream.pending is None
    assert h.shape[0] == batch.positions.numel()
    layer._kl_capture = True
    layer._kl_reuse = None
    return config, h.clone(), prepared.clone() if prepared is not None else None


def capture(layer, hidden, kwargs):
    if getattr(layer, "_kl_capture", False):
        layer._kl_indices = kwargs["topk_indices"].clone()
        layer._kl_gain = (hidden.float() @ READ).clone()
        layer._kl_capture = False


def paired(model, state, base, pos, batch, layer, residual, mixer, recorder):
    if state is None:
        return
    from kl_score import compare

    config, h, prepared = state
    # Inputs are identical. K, V, gates and sparse group selections do not depend on Q.
    layer._kl_reuse = layer._kl_indices
    set_q(layer, config["scale"])
    try:
        residual.set_written(h, batch)
        with (
            recorder.with_current_layer(39),
            layer.hc_norms(prepared, model.hyper_connection_mixer.hc_norm) as norms,
        ):
            changed = layer(
                positions=pos,
                hidden_states=h,
                forward_batch=batch,
                ple_batch=None,
                captured_last_layer_outputs=None,
            )
        edit = residual.final_norm(changed, batch, mixer(model.hyper_connection_mixer, norms.output))
    finally:
        set_q(layer, 0)
        layer._kl_reuse = layer._kl_indices = None
    start = int(batch.positions[0])
    assert int(batch.positions[-1]) + 1 == start + len(base) == start + len(edit)
    low = max(0, config["skip"] - start)
    if low >= len(base):
        return
    ids = np.load(HERE / "kl" / (str(config["i"]) + ".npy"), mmap_mode="r")
    end = start + len(base)
    next_ids = np.zeros(len(base) - low, dtype=np.int64)
    offset = config["start"] + start + low + 1
    y = ids[offset : config["start"] + end + 1]
    next_ids[: len(y)] = y
    target = torch.as_tensor(next_ids, device=base.device)
    result = compare(
        base[low:], edit[low:], HEAD, target, layer._kl_gain[low:], config.get("batch", 512)
    )
    if len(y) < len(result):
        result[-1, 2:4] = np.nan
        result[-1, 15] = np.nan
    out = HERE / "active.bin"
    with out.open("ab") as f:
        assert f.tell() == (start + low - config["skip"]) * result.strides[0]
        f.write(result.tobytes())
    if config.get("validate"):
        print("KL compare", start, len(result), result[:, 0].max(), result[-1].tolist(), flush=True)


def patch(text):
    def replace(a, b):
        nonlocal text
        assert text.count(a) == 1, (a, text.count(a))
        text = text.replace(a, b)

    key = "        output = super().forward(\n            input_ids=input_ids,"
    replace(key, "        import kl_hook\n        kl_hook.begin(self)\n" + key)
    key = "                layer = self.layers[i]\n                if i + 1 < self.end_layer:"
    replace(
        key,
        """                if i==39:
                    import kl_hook
                    kl_state=kl_hook.prior(self.layers[i],hidden_states,prepared_norm,forward_batch)
"""
        + key,
    )
    key = "        if overlap_indexer:\n            with torch.cuda.stream(self.alt_stream):"
    replace(
        key,
        """        if getattr(self,"_kl_reuse",None) is not None:
            attention_kwargs["topk_indices"]=self._kl_reuse
        elif overlap_indexer:
            with torch.cuda.stream(self.alt_stream):""",
    )
    key = "        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)"
    replace(
        key,
        """        if self.layer_id==39:
            import kl_hook
            kl_hook.capture(self,hidden_states,attention_kwargs)
"""
        + key,
    )
    key = "        if shards_rows:\n            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)"
    replace(
        key,
        """        if self.end_layer==40:
            kl_hook.paired(self,kl_state,hidden_states,positions,forward_batch,self.layers[39],residual_batch,_MixStreams,get_global_expert_distribution_recorder())
"""
        + key,
    )
    compile(text, "qwen4_exp.py", "exec")
    return text


if __name__ == "__main__":
    assert os.environ.get("SCAN_DISPOSABLE_POD") == "1"
    path = Path(importlib.util.find_spec("sglang").origin).parent / "srt/models/qwen4_exp.py"
    backup = path.with_suffix(".py.original")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    path.write_text(patch(backup.read_text()))
    print("Installed in", path)
