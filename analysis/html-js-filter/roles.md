# How Qwen chooses a check to repeat

**A first call is an incomplete measure of this bug.** At line 1511 the failure is visible in the whole branch. The model took a branch that needed several rules, repeated one local test and exited. A recursive call would have been one way to cover the remaining rules. Equivalent inline code also works.

- [Generated branches and tests](#what-the-code-does)
- [From an operation to a name](#from-an-operation-to-a-name)
- [Where this shows up in the replay](#where-this-shows-up-in-the-replay)
- [Data and reproduction](role-methods.md) · [Feature map](../qwen4/README.md) · [Original case](README.md)

## What the code does

In the [second draft](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1497), the first two regex calls and a separate `data:` branch form a decision list. The latter has a nested exception. An unanchored search over the whole value can already cover some suffixes. A prefix rule on the whole value cannot cover the same prefix after `=`. Repeating just the first regex loses the third branch. The [submitted program](../../transcripts/base/terminal-bench-4.1/html-js-filter/artifacts/app/filter.py#L230) loses the suffix branch altogether.

The [replay's next-token distribution](role-closures.csv) gives the time course. At ` if` (27,759), ` _` has probability 97.87%. At ` _`, `SC` has 98.22%. After `tail`, the combined closing token `):` has 57.98% and `)` alone 41.05%. The latter is compatible with more tests or simply finishing the condition. Even a closed condition leaves room for a second guard. After the newline following `return True` (27,772), the shorter indent has 98.45% against 1.54% for staying inside. After that indent, ` return` has 99.16% against 0.46% for ` if`. This is where the evidence for ending the branch becomes strong. The earlier [MTP results](forecast.md) address anticipatory name choice, a different observable.

### Name choice versus behavior

On small programs, two earlier guards return true. One tests a prefix, the other a suffix. A wrapper then extracts a tail. We vary the instruction, the names, their definition order and which guard implements which operation. Prompts in this panel end with `if _`. Each row below contains 32 greedy continuations. The [branch table](role-branches.csv) gives the sampled code and its four-entry Boolean truth table. The counts measure the expression on abstract guard outcomes. Some outcomes are unreachable after a guard on the whole input.

| Request | Starts with wrapper | OR | AND | Just one |
|---|---:|---:|---:|---:|
| No hint | 0 | 22 | 0 | 10 |
| Apply the full check | 2 | 32 | 0 | 0 |
| Apply the recursive check | 32 | 32 | 0 | 0 |
| Apply both checks | 0 | 20 | 12 | 0 |
| Needs both the start and end checks | 0 | 1 | 31 | 0 |

Under “full”, 26 use an inline combination, four use successive tests and two recurse. Under “both”, all 32 start with the first call even though their truth tables differ. When two named helpers already implement OR and AND, asking for the full check gives 25 OR, six AND and one single test. Asking explicitly for either versus both to pass gives 32/32 OR and 29/32 AND respectively. [Generated outcomes](role-outcomes.csv) · [First-name choices with factored helpers](role-factored.csv)

The [three-rule control](role-coverage-summary.csv) uses reachable inputs. A and B are prefix tests, and C has an exception. All three definitions are visible. Only the use of C in the wrapper varies. A full-check instruction passes five witnesses in 16/16 examples with a call to C, 13/16 with an inline condition, 15/16 with nested guards. All four misses implement C alone. Moving the comment up to the function header increases self-calls from 7/24 to 18/24. For the nested form, explicit recursion gives 8/8. The exact error depends on which implementation pattern is available.

### A closer reproduction of line 1511

Replace the first two guards with a regex match and a regex search. Leave the third as a nested prefix rule with an exception. Use four sets of class labels and four naming families. “Far” puts the same full-check comment at the top of the function. “Near” puts it immediately before the new guard. The suffix must pass the same classification as a stand-alone value.

| Prompt ends with | Full-check comment | Passes five witnesses | Starts with first regex |
|---|---|---:|---:|
| `if` | Near | 16/16 | 12/16 |
| `if _` | Near | 16/16 | 12/16 |
| `if` | Far | 0/16 | 0/16 |
| `if _` | Far | 3/16 | 15/16 |

**The strongest comparison holds the first call fixed.** With the underscore supplied and the comment far away, six branches stop after the first regex, seven repeat both regexes and three cover all three rules. In [12 matched pairs](role-guard-pairs.csv), the first regex guard and its return are identical line for line. The nearby instruction gives 12/12 passes and the distant one 2/12. Of those ten differences, four first appear after one guard and six after two. An early choice of a regex can be compatible with the right program. The original model had already put 97.87% on the underscore. In this synthetic test, supplying it is a conditioning intervention. [Branches](role-sequence-results.csv) · [Grouped results](role-sequence-summary.csv)

Without the underscore, the far condition exposed a different shortcut. Four of four A/B/C examples invented `D`. Replacing the labels with F/G/H gave three H tests and one J test. A/Q/C and Q/M/F each gave four copies of the last prefix. Alphabetic continuation is specific to the A/B/C examples here. The broader failure is to preserve the set of checks when only part of its surface pattern repeats.

In the smaller [A/B/C regex panel](role-rules-summary.csv), changing `search("B")` to anchored `search("^B")` left the near and far split unchanged. Adding an earlier superseded “first pattern” proposal yielded 4/8 passes and “both patterns” yielded 1/8. The header instruction alone gave 0/8. Short prompts thus reproduce omissions without any superseded plan. Extra text changes salience and distance too. The direct evidence for a contribution from the old plan in this particular trajectory remains the [line 1290 intervention](revisions.md).

## From an operation to a name

**The code bodies matter.** In [32 balanced assignments](role-behavior.csv), a neutral prompt chooses the first call 28 times, with a mean 1.36-logit advantage. Asking for prefix or suffix gets the corresponding name in 52/64 cases, as do “begins” and “ends”. Naming the literals A and Z gives 64/64. A request for “second” gets the second name in just 12/32. The interaction between *which body implements the operation* and *which operation was asked for* favors the matching call in all 16 balanced comparisons. It averages +1.80 logits for prefix/suffix, +1.56 for paraphrases, +5.32 for literals and +0.96 with the prefix/suffix instruction above the body. Moving the instruction changes both distance and scope. [Factorial contrasts](role-binding.csv)

Matching an earlier call’s punctuation makes a smaller contribution here. Swapping which source has parentheses moves the margin toward the matching source by 0.04 logits for a bare target and 0.43 for a parenthesized one. Using extra spaces as the width control gives 0.02 and 0.55. [Syntax controls](role-syntax-pairs.csv)

### How early can we read it?

Train a difference vector on two naming families. Average the change from requesting the first call's operation to requesting the second's, balancing spelling, order and operation. Apply it to paired differences in two more families. At ` if`, **layer 23 output stream 1** separates the requested call in 16/16 pairs, also 16/16 for “begins/ends”, 16/16 for “first/second” and 15/16 for the earlier instruction. Mean cosines are .31, .22, .16, .19. At layer 22 the corresponding counts are 16, 13, 11, 12. This tests the sign of a change between paired examples. It cannot establish commitment on one prompt. [All layers and streams](role-decode.csv)

### Can the signal change a choice?

Swap activations and let the model recompute all downstream operations. Each cell is the mean change in the second-minus-first name logit margin on eight held-out pairs. The last row uses enclosing function minus first and asks for recursion. “Outputs” are gated attention or recurrent outputs before projection. The three preceding positions are newline, indentation and ` if`.

| What changes in the donor | Clean change | Outputs at ` if` | Outputs at three preceding | Outputs at ` _` | Queries at ` _` | Gates at ` _` |
|---|---:|---:|---:|---:|---:|---:|
| Requested operation | 3.45 | 1.11 | 1.86 | 3.34 | 2.94 | 0.16 |
| Implementations, same request | 3.45 | 0.95 | 1.67 | 3.39 | 2.28 | 0.00 |
| Paraphrased operation | 3.31 | 0.91 | 1.63 | 3.34 | 2.83 | 0.20 |
| First → recursive | 5.97 | 2.58 | 3.72 | 5.84 | 4.33 | 0.28 |

[Live effects](role-effects.csv) · [Per-example verification](role-verify.csv). These interventions overlap. The first two rows connect the same four conditions along different edges of a factorial design. Swapping at ` if` alone never flipped the winner in those two rows. Both sets of target-output swaps reproduced all eight donor winners. Earlier context has a causal effect, and the address still depends on the computation at the underscore.

### What does a query carry?

Keep the recipient fixed and swap in two donors, one for each intended call. Compare their effect on the recipient's second-minus-first logit margin. A positive number tracks the call order in the recipient. Each cell averages eight pairs. The first two rows are raw pre-normalization queries across all ten sparse layers at ` _`. The last two are individual head outputs after attention and gating.

| Transfer | Same layout | Swap donor names | Other names | Reverse donor definitions |
|---|---:|---:|---:|---:|
| Queries, change request | +2.94 | +3.09 | +2.66 | −0.95 |
| Queries, change bodies | +2.28 | +2.23 | +1.77 | −2.05 |
| L27H9 output, change request | +0.70 | −0.72 | +0.06 | +0.69 |
| L39H3 output, change request | +0.91 | −1.13 | −0.31 | +0.70 |

**Query transfer depends on how the definitions line up. The two heads’ outputs follow spelling.** After renaming, the outputs give a negative shift in 8/8 pairs per head, including when only the bodies change. Under the operation switch, L27H9 attention to the second call name rises by 32.7 percentage points and the first falls by 20.6. For L39H3 the changes are +27.6 and −38.5 points. L23H0 and H8 output swaps still transfer +0.27 and +0.41 on average with other names. [Paired transfers](role-crossover.csv) · [Attention by source](role-edges.csv)

Reversing definitions preserves which names are called in which order. The clean donor still moves the right way (+2.88). With just layers 31, 35 and 39 queries transferred, reversing definitions changes +1.64 to −1.08 for a request swap, +0.92 to −1.75 for a body swap. In contrast, putting 3, 7, 15 or 30 tokens between definitions and wrapper retains positive effects in every pair. Fifteen tokens equal one definition. Padding before or between definitions and inserting an unused function also preserve the sign. This narrows the hypothesis to a dependence on relative order or on the associations between definitions and calls. A simple fixed token offset fits poorly. These tests leave ordinal identity, operation order and the exact code used to bind them unresolved. [Distance controls](role-distance.csv) · [Layer groups](role-stage.csv)

A single average vector loses information. Across 16 neutral recipients in six held-out families, adding the average operation query change moves the gap only +0.11, with the second name winning 1/16 before and after. The recursion vector moves the wrapper gap +3.60 and the wrapper wins 8/16 instead of 0/16. The full-check vector moves it +0.59 with no wrapper wins. [Vector tests](role-vector-summary.csv)

## Where this shows up in the replay

Project the saved layer-23 attention input onto the **full minus first** direction learned from short programs. Remove the component parallel to **second minus first** to limit simple order effects. Compare every `if _` in this replay. Standardize using the 128 other sites, excluding the two original regex calls and the new call. Ranks include all 131.

| Readout | At ` if` | At ` _` |
|---|---:|---:|
| Full minus first, orthogonal to ordinal | +2.15 SD, rank 4 | +3.37 SD, rank 2 |
| Recursive minus first | +0.57 SD, rank 41 | +1.79 SD, rank 6 |
| Recursive minus full | −1.37 SD, rank 115 | −1.81 SD, rank 130 |

The suffix site resembles the broader check cue, with relatively little evidence specific to recursive implementation. Wording, indentation and the presence of a new argument can also drive these projections. At layer 39 the adjusted full direction has fallen to +0.73 SD on the underscore. [Matched contrasts](role-contrasts.csv) · [All sparse layers](role-natural.csv)

### Earlier writes

Trace the layer-23 mixer along the straight line from the mean residual at the two earlier guards to the suffix guard. At ` if`, the adjusted full-check readout increases by 2.51 reference SD. Layer 22 contributes +2.01, of which +1.86 runs through stream 1. The recurrent contribution is +0.30, including +0.38 from head 17 and +0.12 from its channel 104. The remaining feed-forward write contributes +1.71. On the distinct recursive-minus-first direction that same feed-forward write contributes −0.50. The units are standard deviations of the mixer readout. [Layer attribution](role-origin.csv) · [Head and channel attribution](role-delta.csv)

On the recurrent path, the preceding newline and indentation account for +0.26. Direct contributions from the early and revised plans on line 1290 are each below .001 in magnitude. This holds the earlier computation fixed and leaves indirect effects through other layers open. The L16H25 [repetition feature](tail-check.md) also looks weakly diagnostic of recursion. Its output swap at the underscore changes the wrapper margin by +0.03 on average on the discovery set, against +1.59 for L27H9. [Source spans](role-spans.csv) · [Individual tokens](role-sources.csv) · [Head swaps](role-heads.csv)

**L22 expert 113** contributes an estimated +0.91 at ` if` and +0.84 at ` _` to the adjusted whole-check contrast. Its routing weight at ` if` is .154 versus .168 and .150 at the first and second guards. Units 404 and 78 contribute +0.122 and +0.111. Their raw intermediate activations are −2.19 and −4.53 versus near zero in the reference calls. Negative activations can raise a projection through the signed down weights. The reconstructed layer-22 feed-forward writes have cosine above .992 and relative error about 12%. [Expert estimates](role-experts.csv) · [Unit estimates](role-neurons.csv)

On 16 held-out prompts, the estimated routed amplitudes injected into stream 1 decrease for both units in 16/16 full-versus-first pairs. Mean changes are −0.72 and −0.37. Moving the cue earlier gives 14/16 and 13/16 decreases. For “both”, 404 rises in 13/16 while 78 falls in 16/16. These are useful contrast features. Neither is specific enough to identify a recursive plan. [Matched unit responses](role-unit-summary.csv)

### Implications for edits

A reconstructed layer-39 query intervention using one average full-minus-first change moves the replay's `url` minus `SC` gap from −4.13 to −3.16. The recursion direction moves it to −2.92. Even though mean attention on the helper name then exceeds attention on the first regex name (.141 versus .089), the regex still wins. Both name delivery and competing residual contributions matter. [Replay transfer](role-transfer.csv) · [Pairwise scores](role-original-reads.csv)

A useful repair target is **coverage after the first successful guard**. Test the remaining path where that guard fails. Require invariance to definition order and renaming, and check both the third rule and its exception. Preserve permitted inline and delegated solutions. A next-name edit can change the implementation strategy without fixing coverage. The [previous weight edit](kl.md) also affected unrelated positions. These measurements do not validate a new weight change.
