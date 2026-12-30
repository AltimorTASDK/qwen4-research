# How Qwen selects a previous identifier

[Interactive measurements](address.html) · [Reproduction](address-replay.md) · [Per-transcript results](transfer-summary.csv)

On [line 1511](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1511), the draft needs the full check for `tail`. It repeats the narrower regex. The [previous study](forecast.md) found that the auxiliary multi-token prediction (MTP) module switches from the helper to the regex between the newline and ` if`. Here I separate the address of a remembered token from what is retrieved, then test changes to query weights.

**The main discriminator at the last auxiliary query is the contextual state of the earlier underscore.** There is strong selection between two earlier instances with identical ` if _SC` tokens. Artificially increasing positional precision or exchanging their rotary positions does little. The best evidence for a correction is a selective change in how particular heads use content. All edits in this study were derived from the example unless explicitly identified as controls.

## Which part of the address matters?

The auxiliary module gets the main state at ` if` (27759) plus the proposed ` _`. A historical row *i* in this module combines the backbone state through *i* with the embedding of token *i+1*. That means a key at the earlier underscore can use both its left context and the following name token. At the same position, the backbone alone has seen only the left context. This distinction follows the [SGLang MTP implementation](https://github.com/sgl-project/sglang/blob/42783e2d/python/sglang/srt/models/qwen4_exp_mtp.py).

| Source | MTP row | Next embedding | Main name row | Mean MTP attention |
|---|---:|---|---:|---:|
| `def _url_dangerous`, line 1497 | 27612 | `url` | 27613 | 7.23% |
| `if _SCHEME_RE.match`, line 1501 | 27641 | `SC` | 27642 | 26.23% |
| `if _SCHEME_ANYWHERE_RE.search`, line 1503 | 27656 | `SC` | 27657 | 4.04% |

I recomputed just the key side of the selected rows and left all values, sparse selections and the query fixed. The attention softmax, output projection, expert layer, mixer and vocabulary head all respond. The first two columns below measure where the module reads. The last two measure what it predicts. The omitted probability includes uppercase `URL`.

| Change to helper and first regex keys | Helper mass | First regex mass | P(`url`) | P(`SC`) |
|---|---:|---:|---:|---:|
| Baseline | 7.23% | 26.23% | 0.22% | 88.18% |
| Exchange rotary positions | 7.37% | 26.10% | 0.25% | 87.91% |
| Exchange first name embeddings | 5.08% | 29.66% | 0.14% | 83.67% |
| Exchange underscore backbone states | 30.14% | 5.04% | 98.88% | 0.02% |

The name-embedding swap actually increases attention to the regex row that now has the `url` embedding **in its key**. It still supplies the original value. In the previous [value-only test](forecast-values.csv), changing the same embedding in the **value** to `url` made `url` win at 84.6%. The key can distinguish a reference and its value can supply the spelling. These functions are separable.

The cleanest control is the two regex rows. They are 15 positions apart and start with identical tokens. The closer one gets less attention. Swapping their positions leaves the split at 25.9% / 4.2%. Swapping their underscore states gives 4.2% / 25.9%. This rules out a simple two-field address consisting of the local rotary offset and first name token as an adequate explanation here. The states can still encode order and distance from upstream computations. [Key interventions](address-edits.csv) · [Code](address.py)

## Position and numerical precision

Qwen rotates 64 of each head's 256 dimensions here. I recomputed the angles in FP64, formed the rotations in FP64, and returned to FP32 for the dot products. Direct computation using only the relative displacement agrees with separate rotations. I held the projected inputs and selected sparse groups fixed.

| Site | Mean attention on first regex, original → precise | Mean total variation across heads |
|---|---:|---:|
| MTP at ` if` | 26.227% → 26.212% | 0.00066 |
| Backbone layer 35 at ` _` | 8.303% → 8.306% | 0.00079 |
| Backbone layer 39 at ` _` | 15.518% → 15.503% | 0.00075 |

P(`SC`) changes from 88.18% to 88.31%. Removing rotation entirely increases it to 98.36%. Moving all three source keys together by ±1, 2, 4, 8, 16, 32 or 64 positions gives 87.8–90.8%. Rotations influence broad attention distributions, but this local choice is insensitive to more accurate arithmetic. These tests leave earlier recurrent processing and sparse selection intact. [Precision](address-precision.csv) · [Backbone logits](address-backbone.csv)

The main model also lets us follow a one-token shift in the address. At ` if`, compare the two historical underscores. At ` _`, compare the name tokens immediately after them. These are raw pairwise Q·K scores, before sparse selection, softmax, values and gates. A head may prefer one row over the other and read neither appreciably.

| Layer | Current token | Keys compared | Heads preferring first regex to helper | Mean score gap | Gap with rotary positions exchanged |
|---|---|---|---:|---:|---:|
| 35 | ` if` | underscores | 16/16 | +2.11 | +2.14 |
| 39 | ` if` | underscores | 16/16 | +2.31 | +2.46 |
| 35 | ` _` | names | 7/16 | +0.08 | +0.03 |
| 39 | ` _` | names | 13/16 | +1.44 | +1.45 |

No head changed its pairwise winner under this exchange. At the name comparison all 16 heads in each layer also favored the first `SC` over the second `SC`, even with those two positions exchanged. The transition fits a next-token copying mechanism, with real competition between the two names at layer 35. It does not establish a discrete pointer passed from one token to the next.

## What the underscore remembers

At the first regex key, changing just the stored stream 1 to that of the second regex reduces mean attention from 26.23% to 9.89%. Changing just stream 2 leaves 26.41%. All four streams give 8.29% in this one-way replacement. Both first-token embeddings remain `SC`. The earlier stream-2 R-lens observation concerns the **query**. This measurement concerns a **source**.

I also decomposed the S-shaped attention response by integrating its gradient along the line between two stored states and multiplying by the differences in the residual additions at each layer. The score is mean attention at the first regex slot, with the same position, name embedding and competing keys throughout. BF16 casts use a straight-through derivative. The sums agree with the measured endpoints to within 0.001 absolute mass. The attribution depends on the path.

- For the first versus second regex, stream 1 accounts for 0.160 of the 0.180 difference. The largest contributions are layers 25 (0.065), 29 (0.027) and 33 (0.026). Replacing just those individual block additions one at a time reduces mass by 0.058, 0.022 and 0.022 respectively.
- Separating the recurrent attention write from the remaining block addition attributes 0.065, 0.025 and 0.026 to the three recurrent writes. Reconstructed MLP inputs have cosine above 0.9999. The remaining writes fit the shared MoE direction to 4–7% relative error.
- For the helper versus first regex, stream 1 accounts for about 0.148 of 0.190. Here a single layer-25 substitution slightly increases mass. The integrated contributions interact, so these are weaker evidence of a single causal layer for that comparison.

The model can distinguish the first check after normalization from a second check after an earlier return. The measurements do not identify an explicit variable for that distinction. [State swaps](address-streams.csv) · [Integrated gradients](address-origin.csv) · [Recurrent decomposition](address-writes.csv)

## Does the change in attention explain the reversal?

At the newline, the three-step forecast gives `url` and `URL` a combined 99.9% even though mean attention on the first regex (18.36%) already exceeds attention on the helper (9.98%). Averages hide different uses of the same rows. In auxiliary head 12 the helper/regex split goes from 42.9% / 14.9% at the newline to 27.1% / 41.1% at ` if`. Head 11 also reverses. Heads 3 and 14 already read the regex strongly at both horizons. [Per-head scores](address-heads.csv)

For each head at ` if`, I kept the combined mass on the two rows fixed and restored the earlier odds between them. This leaves every other attention probability alone. Restoring just the change to the rotary score term takes P(`SC`) from 88.18% to 87.78%. Restoring the non-rotary term gives 75.17%. Restoring both gives 73.27% and only 1.58% lowercase `url`. Heads 11 and 12 alone account for a +1.16 logit movement in the `url` versus `SC` gap, compared with +2.14 for all heads. [Odds interventions](address-split.csv) · [Implementation](address_split.py)

Thus even perfect transmission of these earlier pairwise preferences would be insufficient. Total mass on the pair, other rows, gates, the incoming state and subsequent computation remain different. The earlier [whole attention write transplant](forecast.md#what-changes-between-the-forecasts) has a much larger effect. A semantic identifier signal would need a downstream path that uses it.

## Weight-level experiments

The [query edits](address_patch.py) target the matrix that projects attention input into Q. They leave query gates, K, V, the sparse indexer and the original checkpoint files alone. Each head gets its own vector of output changes. Stacking those vectors and multiplying by a common input row makes **one rank-one update** before rounding. For input `x` at the target, the simple input row is `x / (xᵀx)`. Other inputs see an update proportional to their projection on that row.

I took the difference between the desired and competing keys, propagated it through the rotation and query RMS normalization, and normalized the resulting gradient by its squared norm. Scale 1 is designed to move the two-key score gap by one unit per head to first order. The actual probability change is nonlinear. The reported weight norms measure the rounded change relative to the Frobenius norm of the Q rows only.

### Auxiliary module

| Update | Relative norm | Target P(`url`) | Other underscore choices changed / 171 | Other operator choices changed / 172 |
|---|---:|---:|---:|---:|
| No edit | 0 | 0.22% | 0 | 0 |
| Earlier auxiliary query direction, scale 2 | 2.96% | 75.8% | 5 | 4 |
| Rotary part of key difference, scale 2 | 0.43% | 77.0% | 1 | 3 |
| Non-rotary part, scale 2 | 0.23% | 69.8% | 1 | 3 |
| Non-rotary part, protect both prior calls | 0.42% | 72.2% | 0 | 2 |

Here is the useful refinement. For the last row, project `x` off the span of the earlier two ` if` query inputs, then normalize the remainder to give unit dot product with `x`. This forces the unrounded weight change to vanish for those two inputs. It also preserved the unrelated `SCRIPT` forecast that the simple edit broke. Mean KL divergence from the unmodified forecast on the 171 other underscore cases fell from 0.00225 to 0.00066 nats. Both changed choices on the 172 sampled other operators agreed with the transcript. Transcript agreement measures behavioral drift, not correctness.

All rows apply the chosen weights globally for a one-step auxiliary forecast. Prefix K/V do not depend on this projection. The higher-horizon rows in [the dose sweep](address-patch.csv) edit only the last auxiliary query. The two fitted examples used to protect calls and the selected strength are specific to this case. [Controls](address-controls.csv) · [Implementation](address_controls.py) · [Compact auxiliary update](address-local.pt)

A simpler generalization failed. I averaged matched call-minus-definition key differences over 13 other helper names in the same transcript, excluding names containing `url` or `scheme`. Removing the corresponding non-rotary direction from each query weight moved P(`SC`) from 88.2% to 92.1%. A blanket penalty for matching a call site is poorly motivated. [Weight controls](address-weights.csv)

### Backbone

The main model makes the actual next-token choice at ` _`. Its relevant keys are at the **name tokens**, one position later than the MTP rows. I recomputed the final five blocks using [the earlier downstream approximation](forecast.md#why-a-late-mask-is-fragile). Changes at layer 35 affect only this query position in that approximation. Changes to Q at layer 39 are especially informative because this last layer has no further layer whose cached K/V could change.

- Steering all layer-35 heads on the non-rotary difference at scale 4 initially gives a `url` minus `SC` logit gap of +11.87. As subsequent writes respond it drops to +5.58, +3.34, +1.67 and finally −4.88. [Downstream trajectory](address-main.csv)
- At layer 39, scale 8 on all heads makes `url` receive 53.0% average attention and `SC` only 0.15%. The logit gap remains −0.55. Further increases make the gap worse. [Scale sweep](address-last.csv)
- At scale 6, editing head 3 alone improves the gap by 1.62 logits. Head 5 alone worsens it by 2.24. Both attend more to `url` after the change. The heads deliver different information through their value and output projections. [Individual heads](address-headwise.csv)
- Selecting heads with a positive effect above 0.1 logits gives 1, 2, 3, 7, 8, 10 and 14. Together at scale 6 the estimated gap is +1.37 and P(`url`) is 79.3%, with a 0.52% change to Q. Those heads average only 29.6% helper attention when averaged with the unchanged heads. [Groups](address-group.csv) · [Code](address_backbone.py)

This is a targeted rescue selected on the failing prefix. It makes the head-specific nature of the problem testable. It leaves open how to predict which heads should change on a new task.

## Does the saved edit work in the running model?

I ran the benchmark's NVFP4 checkpoint with the [SGLang backbone](https://github.com/sgl-project/sglang/blob/42783e2d/python/sglang/srt/models/qwen4_exp.py), without speculative decoding. A [hook](transfer_hook.py) checked the live Q rows against the checkpoint, applied the update to those weights in memory for the entire prefix and generation, then restored them. Each condition used a fresh prefill with zero cached prompt tokens. The prompt ends on ` _`. The model supplies the entire remainder of the name and the argument by greedy generation. This is a test of a downstream correction. It does not force a decision at ` if`.

I used two independent computations of the same seven-head update. One used the saved replay. The [other](transfer_derive.py) reconstructed the last layer's inputs from a live prefill and recomputed the direction there. Their input and output factor cosines are 0.9921 and 0.9919. Both used the same target, preferred key, competing key, heads and strengths. I verified that the two uploaded local factor files matched their local SHA-256 digests.

At scale 6 the [local edit](address-main-39.pt) changed the continuation to `_url_dangerous(tail):`, with 75.2% on `url`. The live fit produced the same call at 70.3%. The three control sites still began with their original tokens. At scale 9 the two fits reached about 92% on `url` but both generated `_url_dangerous_after_url(flat):` on line 1503. The shared `url` token led to a different name. This is a concrete cost of making the direction too strong.

The unprotected update sees earlier inputs on lines 1501 and 1503 with gains 0.862 and 0.850 relative to 1.000 at the target. I made a [protected version](address-protected.pt) by projecting away those two inputs, as in the MTP experiment. Their gains on the saved inputs are below 0.000001 in magnitude, before BF16 rounding. At scale 6 this increases the relative change in Q from 0.525% to 0.990%. [Projection](address_protect.py) · [Live generations](address-live.csv)

| Layer 39 fit | Line 1511 at scale 6 | Line 1511 at scale 9 | Line 1503 at scale 9 |
|---|---:|---:|---:|
| Saved replay | `url` 75.2% | `url` 92.2% | `url` 64.5% |
| New prefill | `url` 70.3% | `url` 92.2% | `url` 64.6% |
| Saved, earlier calls projected out | `url` 64.8% | `url` 93.7% | `SC` >99.9% |

The protected edit kept the correct tokens on both prior calls and the separate `SCRIPT` control at both strengths. Restoring the unmodified weights returned `SC` at the target. At scale 6 the protected edit also recovered the call on all seven padded prompts and with the two earlier regex checks reversed. On eight other transcripts I tried the earliest eligible proposed underscore with a complete prefix below 65,536 tokens. The top token stayed the same on all eight, with some probability changes. Most were already near-certain. This is a small check for damage, with no evidence yet about correcting new mistakes.

## Which part of the left context matters?

I ran 29 fresh, unedited prefixes. At the newline, all 29 three-step forecasts had the right intervening syntax and preferred `URL` or `url`. By ` if` all 29 preferred `SC`. In every case the first of the two regex rows received more mean attention than the second. Each pair below uses physical order in the edited prompt. The columns show the one-step auxiliary forecast's reads at ` if` and the **main model's** winner at ` _`.

| Prefix | First regex mass | Second regex mass | Main winner |
|---|---:|---:|---:|
| Ordinary | 28.7% | 4.6% | `SC` 98.7% |
| Reverse entire checks | 23.9% | 4.6% | `SC` 89.1% |
| First `if` → `elif`, second still `if` | 23.5% | 6.2% | `SC` 98.4% |
| Repeat identical empty-input guard before second | 26.2% | 4.0% | `SC` 98.8% |
| Move the guard from before first to before second | 27.3% | 4.6% | `SC` 98.6% |
| First `SC` → `RX` only | 19.5% | 9.9% | `SC` 89.2% |
| Both `SC` → `RX` | 20.0% | 11.3% | `RX` 54.9% |
| Both `SC` → `RX`, reversed | 18.4% | 13.7% | `RX` 63.7% |

**The best description is a preference for the first check in this sequence.** Swapping complete blocks keeps the earlier slot preferred even when it now contains the search. Both unmodified nine-token continuations, ordinary and reversed, still choose `_SCHEME_RE.match(tail):`. The auxiliary attention ordering by itself does not determine what the main model writes. Even the preceding ten tokens of `if not flat: return False` plus ` if _SC` can be identical at the two reads, with a sixfold difference in attention. The model can use information beyond the immediate suffix. These tests cannot separate an abstract ordinal feature from a richer summary of everything earlier, such as whether any previous regex check has already occurred.

**The first name piece still matters.** I substituted token `RX` for `SC` only in these two earlier calls, leaving definitions and all other references intact. A single substitution at either slot leaves the main winner `SC` in either order. Replacing both makes the main winner `RX` in both orders, while even then the one-step auxiliary winner remains `SC`. Both calls contribute spelling evidence. A change to the first token alone can alter a prediction when propagated through the whole prefix. This is different from changing just one key while freezing what that key returns. The local renames can produce undefined names. These controls are probes of copying.

**Spacing matters less.** Holding the total padding at 64 tokens, I moved 0, 4, 8, 16, 32, 48 or 64 tokens of identical comment lines from between the checks to before them. This holds the positions of the second check and target fixed. Main P(`SC`) ranged from 89.0% to 99.1%. The comparison varies preceding context as well as distance. The earlier key-only position experiments isolate the local rotary effect.

[All order and spelling results](address-order.csv) · [Order tests](transfer_order.py) · [Guard tests](transfer_context.py) · [Full continuations](address-live.csv)

## Does the heuristic fire elsewhere?

I reused the [original rule](forecast.md#a-correction-to-test-at-if) without changing its thresholds. The original calibration prefix was separate from the 66 other trajectory files in the Terminal-Bench 4.1 tree. Those include previous attempts and one partial earlier run of this task. They are not 66 independent tasks.

| Filter | Other transcripts combined |
|---|---:|
| Tokenized input | 36,342,325 tokens |
| Assistant operators in the six-token set | 399,986 |
| Prior helper definition and matching operator–underscore–identifier seen | 84,104 |
| Backbone proposes ` _` | 408 |
| Three- and four-step drafts both predict the shared syntax | 226 |
| Both drafts also agree on the name piece ignoring case | 219 |
| One-step draft conflicts with that agreement | **0** |
| Complete rule fires | **0** |

37 files had no position satisfying the text preconditions. I evaluated every eligible position in the other 29 with the unmodified backbone and reconstructed auxiliary forecasts. This used 97 windows and 16,716,784 prefill tokens including overlaps. For 9,392 eligible positions the complete prefix fit from token zero. Other windows start with at least 32,768 preceding tokens of context. Full-history text is still available to the prefilter. The calibration on the original 27,760-token prefix had four proposed underscores. Only line 1511 fired, with 87.0% `SC` and `url` under both masks.

The most relevant denominator is small. Of the 226 syntax-aligned cases, only 27 used ` if`. Six of the seven cases without early name agreement had the three-step forecast agree with the one-step forecast. The remaining case, [vf2-speedup-networkx line 28698](../../transcripts/base/terminal-bench-4.1/vf2-speedup-networkx/trajectory.txt#L28698), went from `core` at four steps to `pure` at three to `py` at one. The recorded fallback was `_py.is_isomorphic`. Enforcing an early guess would have harmed agreement there. Among the 219 early agreements, 213 recorded the underscore and 208 of those recorded the same name token as the one-step forecast. The recorded transcript can itself contain errors.

This measures how often the rule finds candidates. There were no new positives to estimate correction accuracy or to test the causal masks on. The prefix windows, task mix, underscore convention and Python definition filter all constrain the result. Fresh GPU prefill is also variable. For instance repeated unedited target requests gave 96.1–99.2% `SC`. The server logged a TileLang warning about possible concurrent writes to `Logits` during compilation. I cannot rule out kernel or sparse-selection effects on small differences. The original calibration recovered the same decision on CPU replay and GPU prefill.

[Inventory](transfer-inventory.csv) · [Per-file counts](transfer-summary.csv) · [Windows](transfer-windows.csv) · [Forecasts](transfer-results.csv) · [Scoring code](transfer_test.py)

## What to carry forward

The evidence favors improving how particular attention heads select and use context. Higher precision in this local rotary calculation looks low priority. The stream that best separates the two source addresses is different from the stream in which the original lens most clearly showed `url`. The [earlier tests of the superseded proposal](forecast.md#what-changes-between-the-forecasts) found that removing its direct reads at this point moved P(`SC`) by less than half a percentage point. Its indirect influence is still possible.

A useful training experiment would make the system predict a reference to an in-scope definition at the operator, then test whether the same reference can be recovered through ambiguous prefix tokens. Give it pairs with the same first name piece, varying distance, previous successful calls, order and whether repetition is correct. Use both corrections and examples where an early plan should be abandoned. Select heads by **held-out whole-call improvement**. Protect legitimate neighboring calls by projecting updates away from their input subspace, and compare with an equal-norm control. A role-only subtraction already failed here.

The protected edit supplies the desired source and the strongest distractor by hand. It demonstrates a way to isolate a correction, while the choice of source on unseen examples remains unresolved. Neither these interventions nor the auxiliary rule establish a benchmark improvement. The [original program](README.md) also had later changes that a single corrected draft would not address.
