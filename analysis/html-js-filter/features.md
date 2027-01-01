# How an earlier call supplies the wrong name

[Qwen4 map](../qwen4/README.md) · [Reproduction](feature-replay.md) · [Live controls](feature-summary.csv) · [Original draft](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1511)

The strongest evidence for a compact code is on the **value side** of copying. In the last backbone layer, separate coordinates carry evidence about the initial letter and capitalization. In the auxiliary forecaster, just two value coordinates carry a large, transferable case effect. The source address depends on context, and a change in the address can deliver several of those features together. No individual channel tested here acts as a general instruction to repeat the first call.

This study concerns the draft that applied a narrow regex to `tail`. The [earlier study](README.md) covers the two `flat.startswith` choices and the final program. Positions and coordinates below start at zero. All probability tables use the full vocabulary. The gap is logit(`url`) − logit(`SC`). Uppercase `URL` cannot complete the lowercase helper.

## What the query edit delivers

At the shared underscore, token 27760, I reconstructed the [protected rank-one query edit](address.md) at scale 9 in backbone layer 39. I then transplanted individual components of the resulting attention read, retaining the original query for every other component. These tests use a replay-anchored final layer with the MoE and mixer responding. Results for these partial transplants are estimates.

| Gated coordinate | Value at helper / regex | Change in gap alone | Loss from omitting it from the edit |
|---|---:|---:|---:|
| H10 C87 | +1.80 / −6.81 | +0.372 | +0.565 |
| H3 C186 | −6.28 / −0.58 | +0.502 | +0.353 |
| H8 C79 | −0.23 / −3.95 | +0.122 | +0.637 |
| H3 C45 | +0.65 / −7.78 | −0.464 | −0.224 |
| H10 C114 | +1.93 / −3.59 | +0.249 | +0.359 |

The value column is the shared V input to the indicated head before gating. The edit changes attention weights. For H3 C186, the change in the definition's contribution to the read is −5.38 out of a net −5.41. For H8 C79, the helper and first regex together account for only −0.025 of +3.71. Other positions matter. [Read decomposition](feature-main-edit.csv)

| Components transplanted from the edit | Gap | P(`url`) | Winner |
|---|---:|---:|---|
| None | −4.13 | 1.6% | SC |
| Largest 16 | −0.20 | 43.9% | SC |
| Largest 32 | +0.49 | 60.6% | url |
| All except those 32 | −1.57 | 17.1% | SC |
| Largest 64 | +1.97 | 87.0% | url |
| Complete edit | +2.32 | 90.7% | url |

The ranking uses absolute integrated contributions on this example. The best of 64 random sets of 32 matched for head counts reached −2.86. These are sufficiency tests on the fitted contrast. They do not estimate a minimum circuit or generalization to new tasks. [Transplants](feature-main.csv) · [Controls](feature-main-null.csv) · [Live behavior of the full edit across 67 transcripts](kl.md)

### Initial letter and case separate in layer 39

- **KV0 C186** distinguishes `url` from other names after ` if _` with AUROC 0.998 on the later replay suffix (15 versus 112 positions). Its means on standalone `url` and `URL` tokens are −5.68 and −5.66. Other tokens also give strong responses. After excluding both names and their case variants, U has the lowest mean among alphabetic initials for lowercase, uppercase and title case without leading spaces. H3 C186's isolated change raises `url` and `URL` logits by 0.369 and 0.406. Its ten most boosted alphabetic tokens all begin with U.
- **KV0 C45** shows a parallel S-initial pattern. Among 95 distinct lowercase S-initial token types the mean is −4.48. The next lowest initial averages −0.22. Under the edit, H3 C45 moves in the opposite direction from H3 C186 in its effect on the target gap. A head can carry opposing components.
- **KV0 C1 and KV1 C87** have the largest mean case contrasts on 80 paired token types and match their respective directions on all 80 held-out pairs. H10 C87 raises `url` by 0.211 and lowers `URL` by 0.321. Changing just the two shared V coordinates from regex to helper at the first regex raises the gap only 0.094. Even replacing the full V there leaves `SC` ahead by 3.07.

The replay contains repeated code. The initial-letter grouping was chosen after inspecting responses. Some uppercase groups are small. Labels denote measured tendencies within these comparisons. [Activation profiles](feature-context.csv) · [Selectivity](feature-selectivity.csv) · [Initials in V](feature-letters-in.csv) · [Initials in output](feature-letters-out.csv) · [Output probes](feature-main-probes.csv) · [Case pairs](feature-main-case.csv)

## What changes by ` if`

The one-step MTP forecast uses the backbone through ` if` and the proposed underscore. The three-step forecast begins at the newline. Both condition on the same final underscore. Earlier source rows combine the underscore states at 27612, 27641 and 27656 with the following `url`, `SC` and `SC` embeddings. The backbone reads name tokens one position later. A reconstructed MTP forecast is a diagnostic and does not establish what the sampler used.

| Intervention at the final auxiliary step | Gap change | P(`url`) | P(`SC`) | Winner |
|---|---:|---:|---:|---|
| One-step baseline | 0 | 0.22% | 88.18% | SC |
| Earlier normalized query, late selected keys | +5.02 | 15.17% | 39.53% | URL |
| Earlier weighted values, late gates | +6.48 | 30.96% | 18.76% | URL |
| Earlier gates, late weighted values | −3.76 | 0.006% | 96.76% | SC |
| Earlier weighted values and gates | +6.02 | 10.58% | 10.08% | URL |
| Exclude first regex row and renormalize | +7.13 | 57.57% | 18.22% | url |
| Supply `url` in just that row's V projection | +8.63 | 84.61% | 5.95% | url |

The query steers several sources at once. In heads 11 and 12 the largest individual changes in the regex versus helper score come from rotary pair 26/58 (+0.308 and +0.256). Restoring that pair alone changes the output gap by +0.280 and −0.043 respectively. Across heads, the largest single score change is H7 C187 (+0.417), yet restoring it moves the output gap by only −0.018. These are changes to **query content at fixed positions**. They are compatible with the [small effects of exchanging rotary positions](address.md).

H5 C183 and C34 individually contribute +0.709 and +0.628 logits when transplanted from the earlier gated reads. A full return to earlier gates works against the helper on the late reads. The effects interact. On the late reads, the late gates already mitigate some of the shift. [Query terms](feature-query.csv) · [Query interventions](feature-qswap.csv) · [Gated values](feature-value.csv) · [Path totals](feature-path.csv) · [Transplants](feature-patch.csv) · [Matched controls](feature-random.csv)

### Two channels convey capitalization

Starting with the first regex row, I varied only its supplied name embedding when projecting V. K, the attention distribution and the rest of the input stayed fixed. KV1 supplies heads 8–15. Replacing only C192 and C149 there with their `url` values moves the gap from −5.98 to −0.24. Replacing every other V component leaves −2.37. Neither subset suffices alone. Within the pair, passing the change to heads 10 and 14 alone gains 5.28 logits. The other six heads alone gain 0.34. [Interventions](feature-kv.csv)

The initial [37 names](feature-names.csv) suggested capitalization. I reserved those names and all their case variants, then sampled 256 different alphabetic strings whose lower, upper and title forms were each one token.

| Auxiliary value | Lowercase mean | Title case mean | All caps mean |
|---|---:|---:|---:|
| KV1 C192 | +1.95 | −3.87 | −2.43 |
| KV1 C149 | +3.36 | +3.48 | +7.77 |

Every lower/upper pair has the same sign on both coordinates. Passing just their difference to the downstream computation favors `url` over `SC` in 256/256 comparisons, by 6.06 logits on average. For each supplied word, the average improvement in its own lowercase versus uppercase gap is 4.684 logits. The mean across the other 255 word pairs is 4.679. The remaining KV1 coordinates give 2.598 on the supplied word and 1.002 on others. This separates shared case evidence from stronger identity selectivity elsewhere. The pairs all use the same source context.

Across 128 other ` if _` positions in the replay, supplying `url` versus `SC` to the same V projection increases C192 at all 128. C149 decreases in 126 of 128. [Triplets](feature-case.csv) · [All KV1 coordinates](feature-case-axes.csv) · [Position controls](feature-sites.csv)

## Where the address difference comes from

I held the first regex position, `SC` embedding and competing keys fixed. Replacing its backbone state with the second regex state reduces mean MTP attention from 26.23% to 8.29%. P(`SC`) drops to 47.73%, still ahead of uppercase `URL` at 32.05% and `url` at 18.66%. The earlier call's context matters but changing this key alone does not rescue the intended name.

The [state attribution](address.md#what-the-underscore-remembers) identified recurrent writes at 25, 29 and 33. I decomposed their 12,288 normalized and gated value coordinates by projection and stream injection. Layer 25 head 17 is the largest head term, +2.86 percentage points of the 17.94-point contrast, almost entirely through stream 1. Replacing just its contribution lowers mass to 23.94%. Its C5, C4 and C30 contributions are +0.633, +0.433 and −0.442 points. Exchanging C5's contribution alone lowers mass to 25.53%. The two largest positive inputs to C5's contrast are the first regex underscore and its preceding ` if`, measured after the causal convolution. They can carry earlier context.

Exchanging the 64 largest absolute terms across these three layers lowers mass to 20.67%. Head-matched random sets give a median 25.70% with a 5th–95th percentile range of 24.51–26.55%. Exchanging all three writes gives 15.07%. Remaining writes stay fixed. [Head and channel effects](feature-source.csv) · [Inputs](feature-inputs.csv) · [Matched subsets](feature-null.csv) · [Downstream probabilities](feature-key.csv)

## Does the mechanism transfer?

The live model saw eight renamed function triples in both call orders with two guard return values. The two earlier calls had equal token lengths and used the same argument. Each prompt ended at a third ` if _`. The comments below describe the intended referent, leaving its spelling implicit except in the final control.

| Cue | First call wins | Second call wins | Enclosing helper wins | Mean first − second logits |
|---|---:|---:|---:|---:|
| None | 30 | 0 | 2 | +1.95 |
| Repeat first | 28 | 0 | 4 | +1.91 |
| Repeat second | 29 | 0 | 3 | +1.54 |
| Run the full check recursively | 0 | 0 | 32 | +1.56 |
| Repeat second with its exact name | 0 | 32 | 0 | −3.84 |

These are next-token choices on short synthetic Python prompts. The first-call preference survives exchanging the names. Explicitly naming the second check reverses the preference. The naming control adds a recent literal occurrence, so direct copying could explain the improvement. The full-check cue also works without a literal name. This supports testing a correction that resolves **which check** to apply before copying spelling.

For the first four conditions I swapped the incoming values to layer 25's output projection between the two earlier underscores, then let all subsequent writes and caches respond. Full H17 swaps change the first-minus-second gap by −0.018 logits on average with no winner flips. C5 alone changes it by −0.021, C4/5/30 together by −0.019, and three unrelated H17 channels by −0.030. The absolute changes are similar across these controls. Even the signs of the original C4 and C30 contrasts reverse on 29 and 30 of the 32 distinct source-prefix pairs. H17 has no demonstrated general role as a first-call switch.

There is another warning about using MTP as a decision rule. Averaged raw MTP Q·K scores favor the first call in only 28/128 clean prompts, even as the main model chooses it 87 times. H17 swaps shift this average toward the first call by 0.154 without changing main winners. These pair scores omit gates, competing tokens, values and all subsequent computation. The main decision cannot be inferred from that average.

[Live table](feature-test.csv) · [Summary](feature-summary.csv) · [Repeated baselines](feature-repeat.csv) · [Named control](feature-named.csv) · [Prompt generator](feature_prompts.py)

## Implication for a fix

A correction should discriminate a call to the enclosing predicate from a repeated inner test. The spelling channels would be poor targets for a global edit. They also serve legitimate copies. A useful test of a future selection edit is whether it follows explicit first, second and full-check cues across name permutations while preserving correct repetitions. Require a change in the main next-token distribution and check unrelated-token drift with the [paired KL procedure](kl.md). These measurements establish no universal weight fix and do not identify an exclusive path from the superseded wording on [line 1290](revisions.md).
