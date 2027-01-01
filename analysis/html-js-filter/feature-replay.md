# Reproducing the feature measurements

[Study](features.md) · [Qwen4 map](../qwen4/README.md)

## Inspect or rerun locally

Run these from `analysis/html-js-filter`. The checks use only the standard library and the stored tables. The map is independent of the model installation.

```sh
python -B feature_checks.py
python -B ../qwen4/lookup.py --check
python -B ../qwen4/lookup.py --layer 39 --head 3 --detail
```

Run `python -B run_features.py` for the offline measurements. It needs the [saved replay environment](README.md#scope-and-reproduction), the local vocabulary head and the protected [query factors](address-protected.pt). It fetches missing public weight ranges from the [pinned NVIDIA model](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22). The saved replay SHA is checked by [readouts.py](readouts.py). The runner reindexes selected weights in `.cache`, reuses or rebuilds the MTP key and value cache, and writes the offline tables. It reads the three live result tables already in this directory.

## Measurements

- [Source keys](feature_source.py) use 128 midpoint samples along the state segment from the second to first regex. For a recurrent channel, multiply the gated scalar at each endpoint by the corresponding stream injection, take the difference and project the output column onto the mean gradient in each stream. Sum over streams. This decomposes the change in attention mass with other keys fixed. Compare finite removals from the first state and additions to the second. `feature-inputs.csv` keeps per-position value terms at fixed recurrent coefficients and normalization. Position means the output of the four-token causal convolution. The null samples permute channels within head, 128 draws per subset size.
- [MTP](feature_draft.py) uses the [conditional rollout](forecast_rollout.py). The final query has the same position and proposed underscore. The change in the two-key score is the termwise product of the late-minus-early rotated query and the first-regex-minus-helper key divided by 16. Count the two members of a rotary pair together. Query swaps recompute the entire selected softmax with the recipient's K/V, gates and residuals. Weighted-value swaps import upstream differences including source selection. The last attention injection remains the recipient's throughout.
- [Value substitutions](feature_lexical.py) and [case triplets](feature_case.py) hold the query, selected rows, all keys and the source's backbone state fixed. Only the next embedding in the V calculation varies. `pair` replaces two KV1 coordinates, `rest` replaces the complement and `group` replaces KV1. In the triplet study the complement is within KV1. In the pilot it spans both groups. The supplied word's own margin and the mean margin of the other words use raw vocabulary logits.
- [Backbone](feature_backbone.py) uses an 80/80 split of matched word types, averaging up to four occurrences per form, without forcing common contexts. The final block uses the replay as a baseline for the MLP input and final output. Sparse selection and the gate stay fixed. Expert weights are dequantized and the original runtime activation quantization is approximated. Individual feature edits are activation transplants, separate from the [full live weight edit](kl-replay.md).
- For both downstream paths, rank by absolute integrated gradient times the channel displacement over 96 midpoints. Keep signs in the tables. Straight-through derivatives across BF16 casts and discrete expert selection need not add to the finite difference. Check the residuals in [path totals](feature-path.csv). The largest absolute MTP residual is about 0.63 logits on the gate path. Layer 39 agrees to 0.001. Single additions, leave-one-out effects, cumulative transplants and complements use fresh finite recomputation. For each random draw, select the same number of channels in each head without replacement. MTP and main output controls use 64 draws per size.
- [Natural context profiles](feature_context.py) read layer 39 in bounded chunks, projecting only seven channels. [Letter groups](feature_letters.py) average occurrences per token type after position 27999. They exclude `url` and `sc` in all cases. The output comparison uses all matching vocabulary entries, even those absent from the replay.

## Fresh live controls

The live test uses synthetic token IDs only. Use a disposable environment with the [same image and model layout](kl-replay.md#fresh-model-run), one RTX PRO 6000, and a single client. The instrumented server modifies its local SGLang installation. The original weight files are read-only inputs.

1. Generate the two synthetic input files with `python -B feature_prompts.py`. It uses the pinned tokenizer in [transfer_prepare.py](transfer_prepare.py). Copy `.cache/feature-prompts.json`, `.cache/feature-named.json`, [feature_hook.py](feature_hook.py), [feature_live.py](feature_live.py), [feature_pair.py](feature_pair.py) and [transfer_start.sh](transfer_start.sh) into `/root/scan` in that environment. Keep the model at `/root/model`.
2. From that directory run `SCAN_DISPOSABLE_POD=1 python feature_hook.py` and `bash transfer_start.sh`. After loopback health is ready, use the same directory in another shell. Run `SCAN_DISPOSABLE_POD=1 python feature_live.py`, then `python feature_pair.py`, then `SCAN_DISPOSABLE_POD=1 python feature_live.py --repeat` and `SCAN_DISPOSABLE_POD=1 python feature_live.py --named`. Each request is one prefill ending at the underscore and one greedy prediction.
3. Retrieve [feature-test.csv](feature-test.csv), [feature-repeat.csv](feature-repeat.csv) and [feature-named.csv](feature-named.csv). Compare SHA-256 after normalizing line endings and run the local checks. The original run made 896 main requests (128 prompts × 7 conditions), 128 repeat requests and 32 named controls. Every independently scored argmax matched the sampled token. All three candidate logits matched exactly on every repeated baseline. The runtime issued TileLang warnings about potential concurrent writes. Agreement on the repeats is a check on these measurements, with no guarantee of determinism across environments.

The projection pre-hook reads the normalized, gated 32 × 128 values at layer 25. `single` swaps C5 in H17 between earlier underscores. `trio` swaps C4, C5 and C30. `placebo` swaps C52, C80 and C106. `head17`, `head22` and `head16` exchange entire heads. Each prefill recomputes the backbone from the beginning. Columns h, a and b are the full-helper, first-call and second-call logits. The separate auxiliary score uses the recorded final pre-mixer states at both earlier underscores and the last ` if`. `raw` is first minus second Q·K/16 averaged over heads. `same` supplies the same `SC` embedding to both historical keys, retaining the original backbone states. Suffixes identify individual heads. Neither is a vocabulary prediction.

The live synthetic study uses short raw Python prefixes, no assistant wrappers and no transcript history. Names, guards and instructions share a common template. Repeated prefixes and cues form paired comparisons within one template.
