# Reproducing the operation binding study

[Results](roles.md) · [Feature map](../qwen4/README.md)

## What was measured

Live experiments used the [pinned NVFP4 weights](weights.py) on a single RTX PRO 6000 via SGLang. All live inputs for this study were synthetic Python prefixes. The long-context measurements use the [existing activation replay](../../transcripts/base/terminal-bench-4.1/html-js-filter/activations/README.md). Reconstructed paths, vocabulary readouts, live swaps and generated behavior have separate scopes.

One sample is a prompt or matched pair. Many share a template, names and one of two implementations. Counts describe this panel. They do not estimate population frequencies. Head selection, layer selection and the extra class-label panel were exploratory. The sequence panel repeats eight prompts from the earlier regex panel. Counts across panels should not be pooled.

### Behavior

- [Prompt generator](role_prompts.py) and [base scores](role-base.csv). `a` and `b` are the name logits for calls one and two in execution order, `h` the enclosing function. `p` prefixes indicate probabilities. `flip` interchanges names, `order` reverses definition order, `role` swaps the operations. Shape digits encode the first, second and target call site. Zero is bare, one parenthesized, two extra spaces. All choices share the underscore token. The first four naming families have a full factorial base panel. The other four supply additional transfer recipients.
- [Operation interaction](role-binding.csv). For each assignment of family, flip and order let G be first minus second logit. Take G(prefix request) minus G(suffix request) with the prefix implementation first, subtract the same difference with that implementation second, then divide by four. The same calculation uses paraphrases and literals. The syntax contrast halves the difference between two assignments of parentheses.
- [Factored helpers](role_factor.py) add OR and AND definitions, varying their order and names. [Continuations](role-samples.jsonl) come from greedy decoding up to 40 tokens, with [extensions](role-extension.jsonl) of up to 64 more tokens for five incomplete parses. Every first token agrees with the separately measured winner. [Static interpreter](role_semantics.py) treats a self-call on a delimiter-free tail as OR. Truth-table row order is 00, 01, 10, 11. These abstract truth tables assess the inner branch, including combinations the outer guards can preclude. We inspect only the initial suffix code through its fallthrough, excluding subsequent function definitions.
- [Third rule](role_coverage.py), [regex checks](role_rules.py) and [label controls](role_sequence.py) generate up to 72, 88 and 76 tokens respectively. [Witness interpreter](role_witness.py) inspects the AST without running sampled code. Given labels X, Y, Z, use the five tails X1, Y1, Z1, Z-safe1 and the alphabetic successor of Z followed by 1. Use identity normalization and prepend `p=`. A valid five-bit outcome is 11100. `bits` measures just the suffix, `whole` accounts for the earlier unanchored search accepting Y1. `next_label` records acceptance of the fifth witness, which can also arise from a broad condition. Branch text identifies explicit letter predictions. `has_b` tracks direct calls observed while testing the suffix. Passing these examples is a finite check. [Matched guard pairs](role-guard-pairs.csv) count identical initial lines and show the first difference. `forced=1` includes the leading underscore.

### Causal interventions

[Hooks](role_hook.py) record the last four block inputs, mixed sparse inputs and source scores, plus twelve positions of Q and gated outputs. All synthetic sequences are shorter than the sparse budget. The [attention table](role-edges.csv) uses the causal softmax of the captured normalized, rotated Q and K scores. `a`, `b`, `da`, `db` refer to call and corresponding definition name tokens. A trailing underscore selects the preceding underscore. `base` and `change` describe a paired average. The cue field is a token-ID heuristic and is unused for the name comparisons.

In [base and calibration](role_live.py) and [patch runs](role_trace.py), intervals are half-open and relative to the end of a prefix. For example [−2,−1) is ` if` and [−1,0) is ` _`. The logit reader asserts agreement with the server winner. `att` replaces gated head outputs immediately before projection. `q` replaces the raw query before normalization and rotary encoding, leaving each block's gate and K/V projections to the recipient. `gate` replaces the query gate alone. Later computation runs normally. The identity swaps in [calibration](role-calibration.csv) reproduce all candidate logits and probabilities exactly. Preceding-position swaps constrain attention outputs only, leaving residuals and subsequent calculations active. Fractions are ratios of mean gap changes, not additive shares.

- [Axis construction](role_axes.py) averages paired differences over 16 assignments from families 0 and 1. The operation axis orients prefix/suffix by the implementation that was requested. The wording axis always takes suffix minus prefix. Others use second, full or recursive minus first. [Decoding](role-decode.csv) measures paired differences on all 16 assignments of families 2 and 3. `h` is labeled by completed block, `x` by receiving layer. [Saved axes](role-axes.npz) contain mixed inputs, indexed by sparse layer and the four final positions.
- [Layer and head tests](role_test.py) use four assignments per family for discovery or verification. Averaged vector additions use 16 recipients from families 2–7. The new-name panel and the verification panel overlap. [Crossover](role_bridge.py) uses two donors per fixed recipient. In each pair, change the request or interchange the implementations. Subtract the first transfer's margin from the second's, holding donor naming and definition order fixed within the pair. [Spacing and layer controls](role_distance.py) use controlled insertions or subsets of query layers. The [summary](role-crossover.csv) reports the direct donor change and the transfer effect separately.
- The [unit comparison](role_generalize.py) reconstructs layer 22 from saved pre-block states and actual pre-projection attention outputs. Intermediate amplitude equals SiLU(gate) × up × routing probability × stream injection. Weight scales are decoded from NVFP4. The calculation omits activation quantization. [Unit summary](role-unit-summary.csv) compares each cue to first at the same location and with the same names, bodies and order in families 2 and 3.

### Replay

[Replay sites](role_replay.py) select the exact token pair 413, 696. [Attribution](role_origin.py) integrates gradients through the receiving layer-23 mixer along 128 midpoint steps. Layer 0 includes the starting state. The reference is the mean residual of the two earlier guards at the matching step. Mixing their average differs from averaging two mixed outputs. [Recurrent decomposition](role_delta.py) reconstructs head writes and resolves linear source contributions at fixed normalization. Source `drop` recomputes normalization for the ablated term. [Expert reconstruction](role_experts.py) estimates routed and shared writes from actual MLP inputs. The reference for expert and unit drops is the corresponding earlier mean contribution. [Original-token readout](role_original.py) uses saved final normalized activations for closure probabilities. Its separate layer-39 transfer anchors the MLP input and final outputs to the replay and recomputes the estimated MoE change with fixed selected keys, values and gates.

## Rebuild

From this folder, recompute summaries and check the archives. The first and last commands need only standard Python. Decoding needs the local Qwen tokenizer snapshot in [transfer_prepare.py](transfer_prepare.py).

```sh
python role_report.py
python role_semantics.py
python role_witness.py
python role_checks.py
python ../qwen4/lookup.py --check
```

To repeat live measurements, generate the six input files with `role_prompts.py`, `role_factor.py`, `role_coverage.py`, `role_rules.py`, `role_sequence.py` and `role_distance.py` in that order. Use an isolated disposable SGLang install with the Qwen4 model implementation used by [the transfer study](transfer_start.sh). The hook installer edits that install's model module, checks the expected source anchors and keeps a backup. Copy only the role scripts, generated input JSON files and launcher to `/root/scan`. Put the checkpoint at `/root/model`. Set `SCAN_DISPOSABLE_POD=1` for the server and clients. Create `/dev/shm/scan`, run `python role_hook.py`, then start `bash transfer_start.sh`. All clients must run serially against the dedicated localhost server since they share a request file.

```sh
python role_live.py base
python role_live.py calibrate
python role_factor.py live
python role_trace.py discovery
python role_trace.py mapped
python role_axes.py
python role_test.py heads
python role_test.py verify
python role_test.py vectors
python role_generalize.py
python role_bridge.py
python role_distance.py live
python role_generate.py
python role_extend.py
python role_coverage.py live
python role_rules.py live
python role_sequence.py live
```

For a fresh run, review which samples were truncated before using the fixed list in [role_extend.py](role_extend.py). Collect the CSV, JSONL and NPZ outputs. To rederive the local replay tables, initialize projections with `python -c "from weights import initialize; initialize(layers=[3,7,11,15,19,22,23,27,31,35,39], routers=[22,39])"`. This downloads selected checkpoint ranges into the existing weight cache and rebuilds its index. Run `role_replay.py`, `role_origin.py`, `role_delta.py`, `role_experts.py` and `role_original.py` in order. These require the saved trajectory activations and the study dependencies. The archived reports can be checked without reloading the model.
