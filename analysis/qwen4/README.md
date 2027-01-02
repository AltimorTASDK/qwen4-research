# Qwen4 feature map

This index covers measured parts of Qwen4-35B-A3B in the [NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22). All indices start at zero. Missing entries mean uncharted. Claims describe the linked tasks and contrasts.

## Start broad and drill down

| Region | What to look up |
|---|---|
| 16–18 | Repetition, carryover through the residual mixer |
| 22–27 | Whole-check cues, operation and call order, prefix test, name prediction |
| 31–35 | Competing proposals, earlier labels and contextual keys |
| 39 | Name and letter-case signals, opposing queries, last-layer query edit |
| MTP | Conditional lookahead, source addresses, spelling and case |

Use [lookup.py](lookup.py) from this folder. It reads the [index](index.tsv) with just the Python standard library. Add filters together to narrow a result.

```sh
python lookup.py
python lookup.py --layer 25
python lookup.py --layer 22 --expert 113 --channel 404
python lookup.py --find binding
python lookup.py --layer 25 --head 17 --stream 1
python lookup.py --layer 39 --head 3 --channel 186 --detail
python lookup.py --layer mtp --kv 1
python lookup.py --find case
python lookup.py --feature case-copy
```

The default lists IDs by layer. A filtered query gives one claim per entry. A feature ID or `--detail` adds scope and local evidence paths. Open the linked study for interventions, controls and numerical results.

## Addresses

- Four residual streams of width 2,048 feed learned mixers. A stream tag marks a measured branch or write path. Roles can change with position and layer.
- For routed MoE entries, `E` identifies an expert and `C` indexes its 512 intermediate units before down projection. See [operation binding and reuse](../html-js-filter/roles.md) for the distinction between a cue response and a causal effect on a name.
- Layers 3, 7, …, 39 use sparse attention (QSA). Query heads 0–7 share KV0 and 8–15 share KV1. Each head has 256 dimensions. Q and K rotate pairs `j,j+32` for `j < 32`.
- Other layers use Gated DeltaNet. Head numbers refer to the 32 value heads of width 128. Heads `2j` and `2j+1` share Q/K head `j`. The [proposal study](../html-js-filter/proposal.md) traces an earlier label through recurrent inputs just before a shared name prefix.
- MTP is a separate auxiliary block with the QSA head layout. Row `i` combines the backbone through `i` with the next embedding and predicts token `i+2`.
- `delta` is the normalized, gated recurrent write before output projection. `V` is a shared value before attention weighting. `gated` is one query head after weighting and gating, before projection. Searching a head includes its shared V entries. `QK` addresses selection. `moe`, `mlp-in`, `out` and `mix` label the feed-forward write, mixed input, residual output and stream mixing respectively.

## Maintaining the map

Keep one stable ID per measured relation in [index.tsv](index.tsv). Use commas for coordinate sets and a dash for axes without an assignment. Channels identify native coordinates. A behavioral label can span multiple coordinates. Add a specific scope and supporting study or table under `analysis/`. Update an existing claim when better evidence changes its limits. Keep run history, numerical sweeps and hypotheses in study folders. Run `python lookup.py --check` after changes.

| Evidence | Meaning |
|---|---|
| lens | Projected vocabulary readout |
| read | Attention distribution or score |
| contrast | Matched activation difference |
| path | Intervention or attribution on a reconstructed path |
| live | Intervention with model recomputation |
| edit | Fitted parameter intervention |
