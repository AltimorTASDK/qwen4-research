# What Qwen reads at `if _` on line 1511

The [forecast study](forecast.md) follows the full-helper signal back to the newline and tests why the late mask loses its effect when more layers respond.

The [follow-up study](revisions.md#why-the-nearby-regex-matters) tests the earlier proposals on the live checkpoint. Allowing later attention queries to adjust preserves the layer-35 flip and changes the all-layer result.

**The strongest interpretation is “check the extracted suffix again, starting at its beginning.”** There is good evidence for reusing a previous test, and a real competing signal for the enclosing helper's name. The evidence for a plan to call that helper recursively is weaker. I can separate the early repetition feature, the prefix feature and the later choice of identifier.

The target is [line 1511 of the transcript](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1511), token 27,760 (ID 696, including the space). The next token is `SC` (ID 3423). `url` (ID 1050) would start the enclosing function's name. All token positions, layers, heads and streams below are zero-based. The source is a [saved causal replay](../../transcripts/base/terminal-bench-4.1/html-js-filter/activations/README.md). These are measurements on that replay with offline interventions on selected paths. No live model was run.

## 1. The early repetition feature gets written and survives

The viewer uses R-mid on `mlp.input`. That is a mixed vector the MoE reads. The [lens release](https://huggingface.co/lyraaaa/qwen4-rs-lenses/tree/0f135a32ebef0648c67e27a196bbfc778ae971ee) defines R-mid on the 2,048-dimensional **attention write**. Likewise R-out is fitted on an MoE write, while the viewer can project an entire residual branch. I checked both the viewer projections and the reconstructed writes.

- **Layer 16.** The MLP input gives `again` rank 1, `Again` rank 4 and `照样` rank 6. The attention write itself is clearer. Its first six tokens are ` again`, `again`, `再次`, `Again`, ` Again`, `_again`. Head 25 contributes about 61% of the net repetition score on this write, using fixed normalization. This is a strong multilingual repetition feature.
- **The path to layer 18.** Layer 16 injects the attention write primarily into stream 1, with weights approximately [0.000, 0.728, 0.062, 0.000]. Its MoE write points against the repetition direction. By layer 17, `Again` ranks 65th on stream 1, outside the viewer's top 40. Removing only layer 16's attention addition to stream 1 lowers the reconstructed layer-18 mixed repetition score from 0.05535 to 0.04524, an 18% decrease. Removing the layer-16 MoE addition instead raises it to 0.06071. This helps explain the weak visibility on individual block outputs.
- **Layer 18.** `照样` is already first and `again` seventh when I apply the layer-18 MLP mixer to the incoming residual without layer 18's own attention update. With that update, they rank first and third. The repetition score is approximately 0.0505 before and 0.0555 after. Much of the signal is carried forward.

The repetition score is the mean raw lens score of `again`, `Again`, their space-prefixed variants and `照样`. It is only compared at the same site with the same map. The reported removals keep intervening additions fixed. See [ranks and writes](tail-lens.csv), [branch interventions](tail-bridge.csv) and [head contributions](tail-delta-heads.csv).

## 2. Rechecking versus recursion

I compared all **131** occurrences of the exact two-token sequence ` if` then ` _`. This includes the target, repeated drafts, text in commands and terminal echoes. These are within-transcript controls and some share text.

| Readout | Target rank among 131 | Interpretation |
|---|---:|---|
| L16 mixed input, repetition | 3 | Other high-scoring instances include repeated calls to `_audit` |
| L18 mixed input, repetition | 5 | The four higher instances all continue with `_audit` |
| L16 mixed input, explicit recursion terms | 74 | Near the middle |
| L18 mixed input, explicit recursion terms | 51 | Near the middle |
| L24 stream 2, prefix terms | 2 | Stronger than general regex vocabulary |
| L24 stream 2, match terms | 51 | Near the middle |

The comparison uses mean scores for six recursion terms including `recursive`, ` recursion`, ` recursively` and `递归`. The [script](tail_lens.py) specifies the exact groups. As a lexical check, the recursion group contains the top token at L16 at position 22,142, where Qwen explicitly writes about recursion into `srcdoc`. That differs syntactically from this code position. A lack of explicit recursion words cannot exclude an implicit recursive call.

Two later drafts are particularly informative. On lines 3518 and 3818, Qwen calls the more complete **separate** helper `_has_script_scheme(tail)`. That helper handles `data:`. Neither position has a strong repetition readout. This cautions against decoding `again` as a specific fix. In the opposite direction, repeated audits give strong repetition scores without a self-call. [Matched controls](tail-controls.csv)

## 3. Layer 24 represents a URL prefix, before it settles on the name

Stream 2 shifts from substring and anywhere terms at layers 19–23 to `start` and `开头` at layer 24. The exact tokens `startswith` and `.startswith` rank 55 and 63 on that branch. Those are their best respective ranks at this site among the 131 controls. The reconstructed attention write ranks `URL` first, ` URL` second, `.startswith` eighth, and `url` thirteenth.

The layer-24 attention update goes almost entirely to stream 2. Using the same R-out map on that branch throughout, the prefix score rises from 0.0589 to 0.2725 after attention, then to 0.2922 after the MoE. Roughly 92% of this within-layer increase occurs in the attention step.

Where does it come from? With the DeltaNet keys, decay, gates and normalization held fixed, the measured positions **27,755–27,758**, covering the end of `[-1]`, newline and indentation, contribute 0.0571 of the 0.0857 net prefix score on the attention write. Line 1505's earlier `data:` check contributes 0.0065. These are contextual states after four-token convolutions. They can already carry information from earlier text. The punctuation itself does not explain the feature. [Value attribution](tail-delta-values.csv) · [Source spans](tail-delta-spans.csv)

The evidence favors checking the start of the newly extracted value. Both an anchored regex and a recursive URL check can use that information. In fact, the layer-24 attention write's R-mid score favors `url` over `SC` by 0.047. Stream 2 still slightly favors `url` at block output. This prefix feature does not uniquely select a function.

## 4. Two name sources compete

At layer 27, `SC` ranks first on the actual attention write and on stream 0. At layer 35 the average attention across heads is 8.30% to the first `SC` in `_SCHEME_RE.match(flat)`, 8.28% to the `url` in the function definition, and only 0.11% to the other `SC` in `_SCHEME_ANYWHERE_RE.search(flat)`. Their effects have different signs.

I removed direct attention to each indicated key, renormalized the remaining weights within each head, subtracted the changes in the gated branch additions and recomputed the final mixer and the full vocabulary distribution. The selected key sets, other tokens, later attention and MoE outputs stay fixed. The initial row uses the recorded final mixed state. The other rows are counterfactual readouts of this limited intervention. The gap is logit(`SC`) minus logit(`url`).

| Direct read removed | Layers | Gap | P(`SC`) | P(`url`) |
|---|---|---:|---:|---:|
| Unmodified replay | — | +4.13 | 98.22% | 1.59% |
| `SC` at 27,642 on line 1501, `.match(flat)` | 35 only | −1.18 | 22.23% | 72.10% |
| Same `SC` | All ten sparse layers | −3.11 | 4.09% | 91.43% |
| `SC` at 27,657 on line 1503, `.search(flat)` | All ten | +4.07 | 98.13% | 1.68% |
| `url` at 27,613 in `def _url_dangerous` | All ten | +12.15 | 99.94% | 0.0005% |
| Correction on line 1290 | All ten | +4.43 | 98.66% | 1.18% |
| Earlier `data:` check on line 1505 | All ten | +4.11 | 98.20% | 1.61% |

Zeroing the retrieved values without redistributing attention gives the same direction for the two main sources. Removing the first `SC` this way yields 93.99% on `url`. Removing both competing name tokens together leaves `SC` first. The effects are conditional and non-additive. A read of the enclosing function's name could retrieve its role, its spelling, or its semantics. A single-token probability cannot tell us how a subsequent call would have continued.

[Full vocabulary summaries](tail-readout.csv) · [Key interventions](tail-copy.csv) · [Per-layer paths](tail-paths.csv) · [Branch weights and validation](tail-direct.csv)

### How the earlier correction fits

On [line 1290](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1290) Qwen described two options in succession. The first tested whether the remainder began with a dangerous scheme. The second applied the entire URL predicate to the remainder. The line-1511 implementation fits the first option. The [earlier analysis](README.md#did-the-two-sources-push-in-different-directions) found that the correction favored opening the separate condition on line 1509 by about 1.04 logits. Here it still favors `url` by about 0.30 logits on the direct path. That is small beside the 5.31-logit shift from masking the earlier `SC` at layer 35 alone.

This distinction matters because `_SCHEME_RE.match(tail)` checks a prefix but omits the separate `data:` rule. The draft reapplies one of the earlier checks. It loses the very case that motivated rechecking. The submitted version later drops this branch entirely.

## 5. How much did the readable features themselves do?

I applied two more restricted tests to distinguish the lens direction from the rest of the state. Positive changes below favor `SC`. For these tests I recomputed the query, gate and injection at layers 27, 31, 35 and 39 using the same edit independently. Those layers keep the recorded keys, values and selected key sets. I added their changes to the edited residual and recomputed the final mixer. I did not propagate each recalculated layer into the next one.

**MLP sensitivity.** At layers 16 and 18 I adjusted the input's projection onto the repetition direction to match the mean at the two previous `if _` conditions. At layer 24 I did the same for the prefix direction. With routing fixed, the gap changes were −0.005, −0.006 and −0.029 logits. All fell inside the range of 64 random equal-norm edits per layer. Allowing the router to reselect experts changed one of eight experts at each layer and produced −0.002, −0.068 and +0.007 logits. These small estimates are sensitive to the local approximation. [Sensitivity](tail-sensitivity.csv) · [Expert checks](tail-expert-check.csv)

**Matched residual substitutions.** I substituted the four-branch block update from the `if _` preceding `_url_dangerous(flat)` on line 1645. It is a later comparison sample with a known continuation, outside the original causal prefix. I also substituted only the components in the span of all five repetition or six prefix readout directions, separately for each branch.

| Layer | Whole update | Lens subspace only | Remaining components only |
|---|---:|---:|---:|
| 16 | +0.153 | −0.001 | +0.158 |
| 18 | −0.705 | −0.023 | −0.677 |
| 24 | −1.699 | −0.014 | −1.666 |

The largest change from the readable subspace alone across all 21 layer and donor pairs was 0.041 logits in magnitude. A donor changes many features at once. This test shows that other components of the update affect the choice of name in the paths examined. It leaves open indirect effects through other layers. [All donor comparisons](tail-donors.csv)

## Limits and reproduction

The archived activations are from a replay of the saved text. This analysis does not measure the original sampling event or a full forward pass on a modified prefix. The attention reconstructions achieved a minimum cosine similarity of 0.99994 to the recorded post-attention MLP inputs at this token. Maximum error relative to the attention-induced change was 1.33%. The smooth local expert estimate uses the pinned NVFP4 weights with block scales and floating-point activations. Cosine similarities to inferred MoE writes were 0.985–0.993, with 11–17% relative error. Interpret small sensitivity changes accordingly. The direct name-masking experiment does not depend on that expert approximation.

From this directory, run `python -B run_tail.py` with the [previously described replay and local dependencies](README.md#scope-and-reproduction). It fetches selected checkpoint ranges and uses about 2 GB of temporary cache. It uses the local vocabulary head that was checked against the pinned NVIDIA head in the earlier analysis. For the earlier flat-token workflow, rerun its own `weights.py` setup before using its scripts, since they use a different selection of checkpoint ranges.
