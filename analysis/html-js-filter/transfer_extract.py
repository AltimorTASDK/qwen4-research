"""Reuse the replay's tensor math on the GPU without importing the local trace."""

import ast
from pathlib import Path


def build(root=Path(__file__).resolve().parent):
    dest = root / ".cache" / "portable.py"
    parts = [
        """import torch
import torch.nn.functional as F
import json
from functools import lru_cache
from safetensors import safe_open
from pathlib import Path

model=Path('/root/model')
index=json.loads((model/'model.safetensors.index.json').read_bytes())['weight_map']
@lru_cache(None)
def tensor(name):
    with safe_open(model/index[name],framework='pt',device='cpu') as f:
        return f.get_tensor(name).cuda()
EMB=tensor('model.language_model.embed_tokens.weight')
HEAD=tensor('lm_head.weight')
N=196608
angles=torch.outer(torch.arange(N),1e7**(-torch.arange(0,64,2).float()/64)).repeat(1,2)
COS,SIN=angles.cos(),angles.sin()
"""
    ]
    for fn, names in [
        ("attention", "bf rms"),
        ("forecast_draft", "w a rotate fuse mix kv pool expert"),
        ("forecast_rollout", "draft_step"),
        ("revision_queries", "mix"),
    ]:
        parsed = ast.parse((root / (fn + ".py")).read_text(encoding="utf8"))
        for f in parsed.body:
            if isinstance(f, ast.FunctionDef) and f.name in names.split():
                src = ast.unparse(f)
                if fn == "revision_queries":
                    src = src.replace("def mix(", "def main_mix(").replace("weight(f", "tensor(f")
                if fn == "forecast_rollout":
                    src = src.replace("scores.topk(512)", "scores.topk(min(512, top))")
                parts.append(src)
    dest.write_text("\n\n".join(parts), "utf8")


if __name__ == "__main__":
    build()
