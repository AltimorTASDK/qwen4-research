# Did the first plan on line 1290 survive its revision?

**Yes, partly.** Qwen gives the earlier wording measurable weight, even after it describes a more complete check twice. The revisions also work. They make a self-call much more competitive. In the recorded code context, the earlier example of calling the narrow regex still wins. Deleting the first proposal alone leaves the same winner.

This is about the [draft on lines 1509–1511](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1509). The [submitted program](../../transcripts/base/terminal-bench-4.1/html-js-filter/artifacts/app/filter.py#L230) later drops the separate suffix branch. The experiment measures a drafting decision and cannot by itself explain the whole benchmark result.

## Which plan was superseded?

The [synthetic follow-up](proposal.md) isolates the contribution of A's last content word, tests which positions carry it forward and separates name selection from the later decision to end the branch.

[Line 1290](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1290) contains a diagnosis followed by three proposals. I kept the diagnosis, including the `0;url=` example, fixed unless indicated. Token positions are zero-based, half-open.

| Label | Tokens | Proposed operation |
|---|---|---|
| A, “Let me add” | 24743–24760 | If the delimiter is present, check whether the remainder begins with a dangerous scheme. |
| B, “Simpler” | 24760–24785 | Apply `url_is_dangerous` to the substring after any `url=`. |
| C, “Let me generalize” | 24785–24810 | Apply that predicate to the original value OR to the suffix. |

B and C agree about the suffix. A can sound like an informal description of B, particularly since a full URL predicate also checks for a scheme at the start. The text never explicitly says that repeating just the regex would omit the separate `data:` rule. It also never says the predicate has to call itself. A factored helper would satisfy the proposal.

## What changed in a live forward pass?

I replayed the original token IDs through `if _` at position 27760 and changed only the indicated earlier text. For each edit I kept all intervening draft tokens fixed. Qwen recomputed the activations following the edit, with normal prefix caching. This isolates the choice of helper given that the suffix has already been extracted. It does not resample the intervening 3,000 tokens.

**Gap** means logit(`url`) minus logit(`SC`). An increase favors the enclosing helper. The [previous analysis](tail-check.md) used the opposite sign. These two next tokens distinguish the beginnings of `_url_dangerous` and `_SCHEME_RE`. They cannot establish an entire continuation.

### Matched edits

I held the proposal block at 67 tokens. For each version I used the endings “Good.”, “OK.”, “That works.” and “That sounds fine.” Comparisons pair the same endings. These are sensitivity checks within one example. They share the rest of the prompt.

| Edit relative to ABC | Mean gap | Change toward `url` | Range of four paired changes |
|---|---:|---:|---:|
| Original proposals | −4.19 | — | — |
| Keep the condition in A, replace the test with “handle the rest as well” | −1.72 | +2.47 | +1.50 to +4.13 |
| Replace all of A with neutral prose | −2.88 | +1.31 | +0.25 to +2.25 |
| Replace B's content with filler | −7.56 | −3.38 | −4.50 to −2.50 |
| Replace C's content with filler | −5.00 | −0.81 | −1.50 to +0.25 |
| Replace B and C's content with filler | −9.81 | −5.63 | −6.00 to −4.75 |
| Change markers to “Ignore that” and “My final decision” | −4.22 | −0.03 | −1.75 to +1.25 |
| Put A last, in order BCA | −8.16 | −3.97 | −4.63 to −3.38 |
| Match the actual helper spelling in B and C | −4.13 | +0.06 | −1.25 to +1.13 |
| Make C name the full helper and the missing `data:` check | −1.34 | +2.84 | +1.50 to +3.50 |

The strongest evidence for interference is the seven-token edit to the end of A. The rest of the proposal block is identical. The strongest evidence for successful updating is the large cost of removing B and C. **All 52 matched prompts still put `SC` first.** Marker wording alone had no stable effect. The explicit `data:` reminder and the specificity of A both mattered more. [All matched scores](revision-matched.csv)

### Deletions and numerical sensitivity

In the [deletion batch](revision-main.csv), BC alone gave −2.75, A alone −10.88, B alone −2.25, C alone −3.63, and no proposals −10.25. Removing the whole paragraph gave −12.13. Explicitly asking for recursion and including `data:` raised the gap to −0.88. Even there `SC` was first. Deletions shift token positions and sparse groups, so these numbers are supporting checks.

The saved replay gave −4.13. Three presentations of the exact unedited prefix on the live server gave −2.88, −3.75 and −4.00 with different cache histories. Thus the change from deleting A is hard to separate from run variation. The matched wording comparison is more informative. Magnitudes near a fraction of a logit deserve caution. The replay and live runs differ in total prefill length, cache history, and output computation.

## How the revised plan affects the computation

I reconstructed sparse attention on the [saved replay](../../transcripts/base/terminal-bench-4.1/html-js-filter/activations/README.md). I measured how the logit gap changes when a query cannot read a particular span, renormalizing the remaining probabilities. **Support** below is the unmodified gap minus the masked gap. There are two versions.

- **Frozen** keeps other attention and MoE additions fixed and recomputes the final stream mixer.
- **Updated queries** passes the changed residual at the query position into later sparse layers. It recomputes their query vectors, gates, head outputs and branch injection, with score changes anchored to the reconstructed baseline. Selected indices, keys, values, recurrent updates, expert writes and other positions remain fixed.

| Source on line 1290 | Frozen support for `url` at 1511 | Updated queries |
|---|---:|---:|
| A | +0.005 | −0.085 |
| Last seven tokens of A | −0.019 | −0.111 |
| B | +0.179 | +0.732 |
| Just `url_is_dangerous` in B | +0.173 | +0.714 |
| C | +0.047 | +0.039 |
| B and C together | +0.232 | +0.806 |
| Whole line | +0.293 | +1.009 |

These effects overlap and do not add. The updated-query result locates a route by which the *revised* proposal affects the choice. In particular, suppressing B's helper name only at layer 23 costs `url` 0.23 logits, and only at layer 31 costs 0.36. Suppressing its reads throughout changes layer 35's mean attention to the defining `url` from 8.28% to 7.71%, while attention to the earlier `SC` rises from 8.30% to 8.48%.

A is still accessible. At layer 31, head 5 gives A 26.1% attention, concentrated on the word “dangerous”, and B 20.3%, concentrated within the helper name. Across the ten sparse layers and all heads, A gets 1.90%, B 3.01% and C 2.57%. The spans have unequal lengths. The model can read both versions and use them differently. The small direct effect of A cannot explain the full live wording effect. Paths through other positions and updates remain unresolved.

### The delimiter behaves differently

After `rsplit("` on [line 1510](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1510), compare `url` with the token `=",`. Both proposals mention `url=`. Yet A contributes **−1.02** logits on the frozen path and BC together contribute **+1.26**. Nearly all of A's negative result comes from its condition, not the seven tokens about the scheme. Layer 39 supplies most of the opposition. The unmodified gap is −0.26 and removing A's direct reads changes it to +0.76. The updated-query estimates are −1.00 and +1.22.

The earlier proposal therefore competes much more directly at the delimiter than at the helper. In the live deletion test, removing A moved the delimiter gap in the opposite direction. The frozen-path sign alone cannot establish what a changed prompt will do.

### Why the nearby regex matters

**Follow-up.** The [broader replay](forecast.md#why-a-late-mask-is-fragile) finds that the layer-35 flip below disappears when recurrent and expert writes also respond. The [auxiliary forecast](forecast.md#what-changes-between-the-forecasts) shows a separate copy effect before the backbone processes the underscore.

At 1511, removing the read of `SC` from [`_SCHEME_RE.match(flat)`](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1501) at layer 35 alone still flips the winner when layer 39 adjusts. The gap goes from −4.13 to **+0.75**. The earlier frozen estimate was +1.18. Removing the identically spelled token from `.search(flat)` across all sparse layers changes the gap by only about 0.06.

One qualification to the [previous result](tail-check.md#4-two-name-sources-compete) matters. When the `.match` token is masked **at all ten layers**, the frozen estimate is +3.11, but allowing later queries to adjust gives **−0.54**. Layer 31 is part of the explanation. Removing its read alone increases layer 35's attention to that same `SC` from 8.30% to 11.39% and decreases attention to `url` from 8.28% to 6.06%. Layer 31's direct effect alone would miss that compensation. The layer-35 result is more robust than the all-layer flip.

[Direct paths](revision-direct.csv) · [Layer breakdown](revision-layers.csv) · [Updated queries](revision-queries.csv) · [Validation](revision-validation.csv)

## How revisions work in the comparison cases

I tested three explanations. A model could stop accessing the first plan. It could keep both plans available and change which one it uses depending on the immediate task. Or the new plan could simply fail to influence the code. The second explanation fits these measurements best.

This distinction has precedent. [Guo et al.](https://lavaei.ieor.berkeley.edu/CICM_2026_1.pdf) found cases where an updated fact was recoverable even when the model selected an old value. Here the revised helper name has a measurable path to the output, and its source receives more total attention than A. This case also has a competing example in nearby code. I used both text edits and restricted attention interventions because they answer different questions, following the general approach of [Thought Anchors](https://arxiv.org/abs/2506.19143). Neither paper establishes the circuit in this Qwen4 replay.

### A successful revision in the same helper

On [line 1901](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1901) Qwen proposes keeping the anywhere check, then reconsiders. [Line 1907](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1907) settles on prefix checks plus the suffix. [Line 1934](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1934) ends the helper with a return. In the live control I measured ` return` versus another ` if` after the suffix branch.

| Text present | Gap favoring ` return` |
|---|---:|
| Original | +2.63 |
| Remove the initial keep-anywhere proposal | +2.88 |
| Remove the final decision | +1.63 |
| Remove both | +1.88 |

The final decision helps by about 1 logit with either version of the earlier proposal. The earlier proposal still pulls the other way by about 0.25. At the output position it receives 2.07% mean attention, slightly more than the 1.92% for the final decision. Success does not require ignoring the earlier proposal. The remaining discussion also favors the newer approach. A subsequent `if` could serve another purpose, so this is a proxy for continuing the checks.

Two less closely matched controls favored their updated tokens even when an earlier option was retained. These compared `html` versus `l` at the parser selection and `\u` versus `\xa` when revising a regex. The latter is especially instructive. In the replay both the old escape and the new escape support the new token on the direct path. Attention to an old token is not evidence of copying it. [Control scores](revision-controls.csv)

### Counterbalanced synthetic trials

I ran new examples on the same live checkpoint. These are controlled comparisons of next tokens, not population estimates. They use hand-written assistant reasoning prefixes, four pairs of identifiers, both orders within each pair, and short or longer contexts. The longer versions insert 225 neutral code comments. There are 16 prompts per condition in the following table. The repeated readouts in the marker and recall batches are sensitivity checks, not independent samples.

Two sentences propose different function names for the same packet. The second proposal has the same wording after each marker. Changing only the subsequent prompt tests whether Qwen names the second choice in a comment or in an `if _` condition.

| Transition | New name first in “My final choice is _” | New name first in `if _` | Mean code gap, new minus old |
|---|---:|---:|---:|
| No marker | 0/16 | 0/16 | −2.79 |
| “Simpler” | 4/16 | 2/16 | −1.75 |
| “Let me generalize” | 3/16 | 1/16 | −1.76 |
| “Actually, instead” | 8/16 | 3/16 | −1.35 |
| “Scratch that. Final decision” | 13/16 | 6/16 | −0.67 |

The strongest marker shares wording with the final-choice query. Asking for the *last proposed function* with that marker yields the newer name only 3/16 times. This is evidence of context sensitivity, not reliable introspective access. In the separate [marker controls](revision-markers.csv), replacing the first proposal with a neutral sentence lets the newer name win 16/16 after “Simpler” and 15/16 after “Let me generalize”. The first proposal clearly affects the result. [Recall and code scores](revision-recall.csv)

The closer analogy is a catalog label checker that tests a registered code and an alias, then inspects a sublabel. The model chooses between the narrower regex and the enclosing helper. Across four identifier sets and two context lengths, after both the old and revised proposals:

- With a previous `if _CODE_RE.match(item)` pattern, the broad helper wins **0/8**. Mean gap is −3.61.
- With `if re.match(_CODE_RE, item)`, preserving the test while changing its surface form, the broad helper wins **6/8**. Mean gap is +1.02.
- Omitting the old wording while retaining the method call yields **1/8**. Naming the enclosing function explicitly in the revised instruction yields **8/8** in these synthetic contexts. In the real draft, correcting the spelling alone has little effect.

[Label results](revision-labels.csv) · [Packet examples with a separate header check](revision-packet.csv)

The code pattern is informative in context. The separate packet examples often favor using a *different* predicate on the payload than on the header. Qwen does not invariably repeat the nearest identifier. The label task has a structurally similar operation on a second piece of the same value, as in the original draft.

## Reproduction and limitations

- [Run the summary and checks](revision_summary.py) with `python -B revision_summary.py` from this directory. This reads the saved CSVs without weights or a GPU.
- For the replay analysis use [the existing local setup](README.md#scope-and-reproduction) and run [revision_paths.py](revision_paths.py) then [revision_queries.py](revision_queries.py) with Python. These load selected BF16 checkpoint ranges. Across 150 comparisons, the minimum cosine between reconstructed and recorded post-attention MLP input was 0.99993. The largest baseline gap discrepancy was 0.011 logits. These checks validate aggregate outputs, not every attention edge.
- For live inference I used one RTX PRO 6000 Blackwell Server Edition, the [pinned public checkpoint](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) and the [benchmark image](../../transcripts/base/terminal-bench-4.1/run.json) `lmsysorg/sglang:nightly-dev-cu13-20261214-42783e2d`. The context limit was 65,536. The longest input was 34,031 tokens. The server was private and used raw token IDs. The server emitted a TileLang compiler warning about a possible write race during kernel compilation. I could not establish a connection between that warning and the measured run variation.
- [revision_live.py](revision_live.py) reconstructs the inputs locally from the replay. It expects `tokenizer-compat/tokenizer.json` from the checkpoint at `.cache/tokenizer.json`. Run it with `main`, `controls`, or `matched` to score a batch against the private server. The live inputs used the saved IDs through the requested position, plus replacements only. There were 15 main, 13 control and 52 matched requests. Each request generates one greedy token and returns unfiltered log probabilities for the requested tokens. Additional input log probabilities come from the same causal prefill. Use the `q` field for the original query position and `offset` for its displacement after editing.
- The four synthetic scripts use only the checkpoint tokenizer at `/root/model/tokenizer-compat/tokenizer.json`. Run [revision_synthetic.py](revision_synthetic.py), [revision_labels.py](revision_labels.py), [revision_markers.py](revision_markers.py) and [revision_recall.py](revision_recall.py) with the same server. All live scripts print JSON lines with the fields in the corresponding CSV. In the label results `order` is the filler condition. In the marker and recall results `plan` is the filler condition followed by the marker index. The `yes` column names the target and `no` the competitor. A third token can win.
- Only the completed batches are included. A further private-prefix batch varying the older predicate across more paraphrases was blocked by automatic approval review. The synthetic label comparisons use invented prompts. No live edit to the original adjacent regex was run. The replay contains the reconstructed trajectory, so none of these measurements recover the original sampling event.

The exact launch command with the checkpoint at `/root/model` was

```sh
python -m sglang.launch_server \
  --model-path /root/model \
  --served-model-name nvidia/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 \
  --port 18243 \
  --trust-remote-code \
  --ple-offload-embedding \
  --ple-offload-backend pinned \
  --mem-fraction-static 0.84 \
  --disable-prefill-cuda-graph \
  --disable-flashinfer-autotune \
  --context-length 65536 \
  --max-running-requests 4 \
  --chunked-prefill-size 4096 \
  --mamba-full-memory-ratio 0.5 \
  --disable-decode-cuda-graph \
  --disable-overlap-schedule \
  --skip-tokenizer-init \
  --log-level warning
```
