# Why both drafts use `flat.startswith`

The [proposal interference study](proposal.md) traces the old wording on line 1290 through the indentation before `if` and the last-layer choice between the helper and the regex.

The [operation binding and reuse study](roles.md) traces the decision back through function definitions, call order and the choice to finish a branch. It tests complete generated conditions on controlled inputs.

The [feature study](features.md) separates source selection, initials and letter case in the repeated identifier. The [Qwen4 map](../qwen4/README.md) indexes measurements by layer, head, stream and channel.

The [full KL scan](kl.md) compares the protected layer-39 edit with the original model over all 67 transcripts. [Explore flagged positions](kl.html).

The [identifier study](address.md) separates positional effects from stored context and tests a rank-one change to attention weights. It includes live results and a cross-transcript check of the forecast rule.

The [forecast study](forecast.md) traces the change from the full helper to the regex before line 1511's underscore. It tests an earlier correction and revisits the layer-35 result with recurrent and expert updates.

The [line 1290 revision study](revisions.md) tests the three proposals separately with live prompt edits and compares them with other revisions.

The [follow-up on line 1511](tail-check.md) traces the repetition and prefix signals at `if _` and tests which earlier identifiers influenced the choice between `SC` and `url`.

**Qwen retrieved the correction and implemented only part of it.** On the second pass, the earlier code influenced the choice to repeat `flat.startswith`. The prose correction influenced a separate condition that inspected the text after an equals sign. That condition called a narrower predicate than the one proposed in the correction.

The evidence comes from [the trajectory](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt) and its [saved causal replay](../../transcripts/base/terminal-bench-4.1/html-js-filter/activations/README.md). Lines are one-based. Layers, heads, residual streams, and token positions are zero-based. Both positions occur in assistant step 5.

## What was available at each decision

- **Line 987** describes a prefix check for a normalized value and a separate search for script schemes anywhere. **Line 1103** explicitly limits the `data:` check to the beginning of the attribute.
- **Line 1107** explains why `0;url=javascript:` needs special handling. It concludes the existing anywhere-search will catch that case. It does not yet identify the problem with a nested `data:` URL.
- **Line 1257** is the first draft, at token 24,287. The relevant earlier rule is line 1103. Averaged over 160 sparse-attention heads, the query gives 5.99% of attention to line 1103 and 0.99% to line 1107. Head 2 in layer 23 gives 39.6% to the end of line 1103, the passage spelling out the prefix policy. These masses measure reads. They depend on span length and do not by themselves measure causal effect.
- **Line 1290** starts 358 tokens after the first ` flat`. Here Qwen explicitly combines the two issues, notices that a refresh value starts with `0;url=`, and proposes applying the full URL predicate to the suffix. The reconstruction shows the connection in both directions of the comparison. At position 24,703, before restating the refresh example, the mean attention to line 1107 is 28.48%. At 24,730, on the end of the word *startswith*, 21.32% goes to the first code line. Both source lines precede these reads.
- **Line 1505** is the second draft, at token 27,673. Now Qwen has both the earlier implementation and its correction. At this ` flat`, mean attention is 16.65% to line 1257 and 7.48% to line 1290. Layer 39 head 14 puts 97.85% on token 24,288, the earlier `.startswith`. Layer 19 head 11 puts 5.75% on the four tokens spelling the corrected prefix including closing punctuation. Across all heads, the proposed fix receives more attention than that literal prefix.
- **Lines 1509–1511** introduce the separate test. Mean attention to line 1290 rises to 22.61% at `if` and 29.13% at ` tail`. The source proposal is visible in the code structure, but its predicate has changed.

## The common layer pattern

The exact token is ` flat` (ID 9766) in both drafts. Both next-token strings are single vocabulary items. The table gives stream 0 vocabulary rank and the difference in R scores for `.startswith` minus `.contains`.

| Layer | 1257 startswith | 1257 contains | 1257 gap | 1505 startswith | 1505 contains | 1505 gap |
|---:|---:|---:|---:|---:|---:|---:|
| 14 | 34 | 1 | −0.115 | 5 | 1 | −0.066 |
| 18 | 3 | 1 | −0.036 | 3 | 1 | −0.105 |
| 23 | 2 | 1 | −0.004 | 3 | 1 | −0.022 |
| 24 | 3 | 2 | −0.00003 | 4 | 1 | −0.046 |
| 25 | 1 | 12 | +0.184 | 1 | 3 | +0.011 |
| 26 | 1 | 6 | +0.124 | 1 | 2 | +0.066 |
| 27 | 1 | 52 | +0.804 | 1 | 33 | +0.717 |

Three details qualify the apparent gradual switch.

1. **The streams disagree.** At layer 24, stream 2 already ranks `.startswith` seventh and second respectively, far above `.contains`. Some branches rank both tokens poorly. The R map was fitted to the common feed-forward write. Applying it to an individual residual branch reproduces the explorer, with no guarantee that a branch is a calibrated predictor.
2. **There is a distinct feed-forward step.** To separate a change of lens from a change of state, project the incoming state, the estimated state after attention, and the recorded output through the same layer-25 map. The stream 0 gap changes by +0.0009 and +0.0018 from attention, then by +0.1876 and +0.0857 from the MoE update. Switching from the layer-24 to the layer-25 map on the incoming state contributes −0.0049 and −0.0304. At layer 27 the second draft has a larger attention contribution (+0.202 versus +0.028), alongside positive MoE contributions in both drafts.
3. **A containment feature is plausible.** At layer 18 the three highest stream 0 tokens in both cases are `.contains`, ` contains`, and `.startswith`. The same lens ranks `.contains` fifth for the unrelated comment-opener test on line 345, before the refresh discussion on line 1107, and fourth on line 6850 where `if flat` continues with ` and`. Python strings express substring membership with `in`. This evidence supports a broad string-test feature. It cannot identify a specific intended Python continuation or a source passage on its own.

## The more informative decision happens before `flat`

These are probabilities from the unmodified final mixed states and the NVIDIA vocabulary head, with a full-vocabulary softmax at temperature 1. Each represents exactly one next token, without sampling filters.

| Context | Completion A | Probability | Completion B | Probability |
|---|---|---:|---|---:|
| 1257 after `if` | ` flat` | 98.59% | space and double quote | 0.13% |
| 1505 after `if` | ` flat` | 62.84% | space and double quote | 34.36% |
| 1257 after `flat` | `.startswith` | 99.989% | `.contains` | 0.0000040% |
| 1505 after `flat` | `.startswith` | 99.975% | `.contains` | 0.0000022% |
| 1509 after `if` | space and double quote | 76.93% | space and `"="` | 21.60% |
| 1510 after `rsplit("` | `=",` | 56.34% | `url` | 43.37% |
| 1511 after `if _` | `SC` | 98.22% | `url` | 1.59% |

An opening quote can lead to several different strings. The 34.36% cannot be assigned to a specific test. The later `url` alternatives are also single tokens, not probabilities for whole expressions.

### Did the two sources push in different directions?

I masked direct attention to each source separately at all ten sparse-attention layers for the specified query. I renormalized over remaining selected keys, held all other residual additions fixed, and recomputed the four-branch final mixer and output contrast. Positive values mean the source favored the first listed token. All numbers are in approximate logit units. Source intervals overlap in some CSV rows and should never be summed.

| Query | First vs second | Earlier code, line 1257 | Correction, line 1290 |
|---|---|---:|---:|
| 1505 after `if` | ` flat` vs opening quote | +0.34 | −0.49 |
| 1505 after `flat` | `.startswith` vs `.contains` | +1.96 | −0.12 |
| 1509 after `if` | ` flat` vs opening quote | +0.13 | −1.04 |
| 1510 after `rsplit("` | `=",` vs `url` | ≈0 | −0.35 |
| 1511 after `if _` | `SC` vs `url` | ≈0 | −0.30 |

At the second `flat`, removing only direct reads of the single earlier `.startswith` token reduces the estimated margin by 1.87, from 17.62 to 15.75. The first draft reinforces the choice. It is insufficient to explain the whole margin. At the preceding `if`, removing the correction increases the margin for ` flat` from 0.61 to 1.10. Masking just the four prefix tokens changes it by only 0.007. The proposed implementation, more than the literal prefix, carries that effect.

The clearest loss of the intended fix occurs on **line 1511**. Qwen used `flat.rsplit("=", 1)[-1]` for the suffix, then `_SCHEME_RE.match(tail)`. The scheme list on lines 1471–1474 contains six script schemes and omits `data:`. The full URL predicate would also have tested for `data:`. The suffix branch therefore failed to implement the planned generalization even when it extracted the intended suffix. The [submitted version](../../transcripts/base/terminal-bench-4.1/html-js-filter/artifacts/app/filter.py#L230) later omitted this separate branch altogether. The two positions here are drafts.

## Scope and reproduction

This analysis uses the continuous saved replay, which can differ from the original agent run. There was no live model inference or pod rental. The two target states are from one replay, so they are related observations. The masking experiment measures direct paths conditional on the saved states. It leaves indirect effects through intervening tokens, recurrent states, future attention choices and expert routing unchanged. It cannot establish what an end-to-end rerun without the paragraph would generate.

- The [R maps](https://huggingface.co/lyraaaa/qwen4-rs-lenses/tree/0f135a32ebef0648c67e27a196bbfc778ae971ee) use layers 0–38. For each branch I used the same projection as the local interpbench saved-trace viewer, with no extra normalization. The raw head readout uses the saved `model.final_norm.output`. I checked that the cached base-model and pinned NVIDIA vocabulary heads were identical.
- Sparse attention was reconstructed from recorded BF16 inputs and [pinned NVIDIA weights](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22). The compressed index chooses 512 complete four-token groups and the unfinished tail. Across 80 checks the lowest cosine similarity between the reconstructed and saved post-attention MLP inputs was 0.99993. The largest error relative to the attention-induced change was 1.70%. This checks aggregate reconstruction, not every edge. The maximum unmodified gap discrepancy at the eight queries was 0.012 logits or less. Small effects should be read cautiously.
- For the crossover, I reconstructed the gated recurrent attention output from the stored inputs using the reverse recurrence over value coefficients. The four-stream difference remaining after attention estimates the MoE contribution. At layer 25, the relative errors against the recorded change in MLP input were 1.21% and 1.31%.
- [Lens ranks](lens.csv) · [Next-token and control readouts](controls.csv) · [Layer decomposition](decomposition.csv) · [Attention to source spans](sources.csv) · [Top keys](heads.csv) · [Direct effects](combined.csv) · [Individual layers](edges.csv) · [Validation](validation.csv)

Run the scripts from this directory with Python 3.12, PyTorch, requests, and the dependencies of the local interpbench checkout. The scripts expect the supplied replay, the cached Qwen tokenizer and vocabulary shard, and the cached lens release. Set `INTERPBENCH` if the checkout is not a sibling of this repository. The weights script fetches only the required projection ranges from the pinned release and creates an ignored local cache. With intermediate tensors, allow about 3.5 GB.

```powershell
python -B weights.py
python -B readouts.py
python -B controls.py
python -B attention.py
python -B sources.py
python -B edges.py
python -B delta.py
```

In the CSV files, `support` is the unmasked minus masked gap. `mean_mass` is a fraction, averaged across heads of one layer. `max_mass` is the total mass on a span for its strongest head, and `token` is that head's strongest key within the span. The separate write scores in `sources.csv` use the intermediate R map and have different units from `combined.csv`.
