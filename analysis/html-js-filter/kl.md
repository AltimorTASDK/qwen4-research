# Where the protected Qwen4 edit changes the next token

[Interactive comparison](kl.html) · [All 19,209 flags](kl-flags.csv) · [Per-transcript totals](kl-transcripts.csv) · [Reproduction](kl-replay.md)

**The intended correction is the largest shift in the corpus.** The edit also changes a nearby explanation, and its small probability changes elsewhere tend to make recorded assistant text slightly less likely. I would keep this as an experimental correction for the example. The evidence does not support using the edited weights globally.

## What changed at the target?

I compared the original NVFP4 model with the [protected edit](address-protected.pt) at scale 9 from the [identifier study](address.md). The prompt is identical for the two models at each position. Forward KL measures the cost in nats of using the edited distribution for tokens drawn from the base model. Reverse KL exchanges them. The two directions can disagree when the edit introduces a confident new prediction.

| Location in html-js-filter | Input | Base top | Edited top | Forward KL | Reverse KL |
|---|---|---|---|---:|---:|
| 1501, first correct regex | ` _` | SC 99.990% | SC 99.988% | 0.000002 | 0.000003 |
| 1503, second correct regex | ` _` | SC 99.999% | SC 99.999% | <0.000001 | <0.000001 |
| 1511, before the shared prefix | ` if` | ` _` 96.4% | ` _` 94.3% | 0.0083 | 0.0148 |
| [1511, intended correction](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1511) | ` _` | SC 98.5% | url 93.0% | **2.582** | **3.722** |
| [1516, reference to the second regex](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1516) | backtick and underscore | SC 93.5% | url 59.9% | **0.777** | **1.350** |

At position 27760 the probability of lowercase `url` rises from 1.40% to 93.03%. The probability of `SC` falls from 98.48% to 6.74%. The two earlier protected calls are almost unchanged. The shift happens mainly **on the underscore**. This is a downstream correction to the main model. The earlier auxiliary forecasts did not participate in decoding here. [Target and preceding positions](kl-target.csv)

The change 22 tokens later is especially informative. The recorded text discusses `_SCHEME_ANYWHERE_RE.search(flat)`. The same edit now favors `url` after the backtick and underscore. Both models saw the original earlier `SC` token because the recorded prefix is held fixed. This shift is a direct effect of the weight change at a new position. A rollout that actually made the correction might never reach that exact sentence.

## How widespread is the change?

I scored all 67 trajectory files, including earlier attempts, over the full 248,320-token vocabulary. Every source token contributes exactly one pair of distributions. I used **0.1 nat in either direction** to flag a large effect and **1 nat** for a severe effect. These thresholds were set before inspecting the scan. They measure effect size. They are not statistical significance tests.

| Predicted token | Positions | Mean forward KL | ≥0.1 | ≥1 | Top token changed among flags |
|---|---:|---:|---:|---:|---:|
| Assistant reasoning | 27,222,591 | 0.001150 | 785 | 3 | 343 |
| Assistant answer or action | 3,967,953 | 0.000483 | 82 | 0 | 27 |
| User or terminal output | 5,336,850 | 0.004400 | 18,007 | 36 | 5,106 |
| System, template and end | 94,962 | 0.003802 | 335 | 3 | 121 |
| **All** | **36,622,356** | **0.001558** | **19,209** | **42** | **5,597** |

Every transcript has flags. There are 867 among 31,190,544 assistant targets (27.8 per million), compared with 3,374 per million in the user and terminal channel. The latter is observed context that the agent generally does not generate. Of the 19,209 flags, 9,745 had the end-of-text token as a winner in at least one distribution. None of those were assistant targets. This is why the browser includes an assistant-only filter.

Median max-direction KL is 0.000206 nat, the 99th percentile is 0.01774 and the 99.9th percentile is 0.07076. Forward and reverse KL both cross 0.1 at 14,955 positions. Forward alone flags another 2,137 and reverse alone 2,117. [Quantiles](kl-quantiles.csv) · [Counts by role, syntax and projection](kl-summary.csv)

**A winner change often reflects a close call.** The two greedy winners differ at 495,044 positions (1.352%). In 353,007 of those, one or both BF16 distributions assign the same score to both winners. The deterministic argmax resolves these by token ID. With FP32 output from the vocabulary projection, 440,009 winners change. Large KL effects survive this precision check more often. Of 19,209 flags, 18,292 still cross the threshold before rounding, including 39 of 42 that remain severe. The precision check uses the same activations.

## Which flags reproduce?

I repeated 21 complete windows, selected because they contained the fit, some of the biggest changes overall, or some of the biggest changes on assistant tokens. Each repeat used the same transcript tokens, starting offset, request length and prefill chunk boundaries. The comparison covers 3,763,566 positions. The selection favors extreme initial results. The overlap below is specific to these windows.

| Measure | First run | Repeat | Same positions in both |
|---|---:|---:|---:|
| Mean forward KL | 0.001791 | 0.001786 | — |
| At least 0.1 nat | 2,926 | 2,864 | 205 |
| At least 1 nat | 17 | 13 | **1** |

**The aggregate size is similar, while the extreme positions move.** At 18 positions, both runs flagged the same change in winning token. Five were in assistant text. Of the 134 initial assistant flags in these windows, 33 met the threshold again. In a separate control with both branches using identical weights, all 196,352 positions gave exactly zero KL. The shorter zero-edit check also gave zero throughout.

Across independent prefills the base model's own top token changed at 315,658 positions (8.39%) in these windows, and the edited model's at 315,125. Those are comparisons between different runs. Each measured KL uses a **shared** upstream state within its run. A high score can be a real response to the edit in that state and fail to reproduce when the state is recomputed. The compiler logged a TileLang warning about possible concurrent writes to indexer logits. The source of the run-to-run variation is unresolved. The results cannot establish that this warning caused it.

I also truncated requests exactly at 26 selected positions to check predictions without any later tokens in the request. The table uses the larger of the two KL directions.

| Source | First pass | Same window repeated | Prefix ending at source |
|---|---:|---:|---:|
| html-js-filter line 1511, intended correction | 3.722 | 2.740 | 3.265 |
| html-js-filter line 1516, nearby discussion | 1.350 | 0.905 | 0.953 |
| kv-live-surgery line 15340, first piece of “Nagle” | 1.092 | 0.0023 | 0.0036 |
| production-planning line 464, terminal text | 3.661 | 0.0141 | 0.0001 |

The `SC` → `url` change on line 1511 persisted in all three. On line 1516 it repeated in the full window. With the shorter request the edit still moved substantial probability, but `SC` narrowly retained the lead at 51.3%. On [kv-live-surgery line 15340](../../transcripts/base/terminal-bench-4.1/kv-live-surgery/trajectory.txt#L15340), the initial shift from ` possibility` to ` Nag` disappeared in both repeats. Only one of the 20 off-fit extreme positions tested with a shortened request remained above 0.1 nat, and it fell below threshold in the repeated full window.

[Same-window totals](kl-matched.csv) · [Each retested flag](kl-stability.csv) · [Three-way comparisons](kl-repeats.csv) · [Short control passes](kl-controls.json)

## Does it make the model prefer url indiscriminately?

The nine flagged switches to the exact lowercase token `url` all occur in the fitted file. In the 66 other transcripts, six positions switch to that token and one switches away. All seven are below threshold. Across the 86 exact ` if _` token pairs outside the fitted transcript, there are no flags. Three greedy choices change there. For example, [payments-pipeline-fix line 38686](../../transcripts/base/terminal-bench-4.1/payments-pipeline-fix/trajectory.txt#L38686) switches from `pending` to `resume` at only 0.050 nat. The recording used `pending`. A KL threshold alone will miss some consequential identifier changes.

The [input projection](kl-names.csv) for the edit is unusually specific. Across the corpus the target has magnitude 0.983, the next highest is 0.656, and the highest outside the fitted transcript is 0.624. Only 549 positions reach 0.5, of which 19 are flagged. Yet 40 of the 42 severe changes have magnitude below 0.2. The size of the query perturbation and its downstream effect can differ sharply.

A conditional intervention gated at magnitude 0.8 would have selected only the target in these data. That threshold is retrospective and would still act at the underscore. A fixed matrix delta applies globally. A decoder that activates a separate branch above that threshold would be a different intervention. The evidence here does not identify a general rule for recognizing errors from the earlier ` if` alone.

## A small aggregate cost

The assistant’s recorded tokens become slightly less likely under the edit. Across the 57 other task families, grouping earlier attempts with their primary run and excluding both html-js-filter attempts, mean negative log likelihood increases by **0.000172 nat per assistant token**. It increases in 54 of 57 families. Resampling whole task families 10,000 times gives a percentile interval of +0.000146 to +0.000198. This is a descriptive sensitivity check for task mix. The trajectories are neither independent tokens nor an independently sampled evaluation suite. [Bootstrap](kl-bootstrap.csv)

Even across all assistant text, only 44.1 of the approximately 5,368 additional nats come from the 867 flagged positions. Many small changes matter in aggregate. Top-token agreement on assistant continuations goes from 78.7118% to 78.7065%. The recorded token can be wrong, including at the calibration target. These scores do not measure task success or the quality of a new rollout.

