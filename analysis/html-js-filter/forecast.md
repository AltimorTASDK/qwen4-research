# When does Qwen switch from the full helper to the regex?

The [identifier study](address.md) tests why the earlier regex wins and whether adjusting the query projection can recover the helper.

**The switch is visible before the backbone processes ` _`. The proposed underscore is already available to MTP.** From the newline, the auxiliary module retrieves a plausible full-helper call with uncertain capitalization. From ` if`, the same module strongly prefers `SC`. Preventing one read of the earlier regex example during that last forecast recovers `_url_dangerous(tail):` without supplying the identifier or argument. The backbone subsequently reinforces the regex. A single late attention mask fails once the intervening computations can respond.

This concerns the [line 1511 draft](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1511). The [revised plan](revisions.md) called for applying the full predicate to the extracted suffix. The regex omits the separate `data:` check. A self-call would restore that check in this example, but leaves the choice of delimiter and potential recursion costs unresolved. The [submitted program](../../transcripts/base/terminal-bench-4.1/html-js-filter/artifacts/app/filter.py#L230) later lost the branch entirely.

## Read the forecasts at the same target

[Qwen's model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) describes one MTP layer trained for multiple steps, without specifying a count. I used the [pinned NVIDIA checkpoint](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/blob/00b1f612ea8c24739c2fc38d010d92ce54349e22/config.json) for the auxiliary weights. Following [SGLang's implementation](https://github.com/sgl-project/sglang/blob/42783e2d/python/sglang/srt/models/qwen4_exp_mtp.py), the first step combines the four pre-mixer streams at position *t* with the embedding at *t+1* to predict *t+2*. Each further step uses the auxiliary layer's returned streams. The [benchmark command](../../transcripts/base/terminal-bench-4.1/run.json) and [replay settings](../../transcripts/base/terminal-bench-4.1/html-js-filter/activations/manifest.json) show no speculative decoding enabled. These are offline predictions from a [continuous replay](../../transcripts/base/terminal-bench-4.1/html-js-filter/activations/README.md). The recorded decoder had no obligation to honor them.

All rows predict **the first token after the underscore**. Alongside them are full-vocabulary [R-out](https://huggingface.co/lyraaaa/qwen4-rs-lenses) ranks on layer 38, stream 2, for the starting position. Those ranks probe a residual branch and have no probability interpretation. Layers, streams and positions are zero-based.

| Backbone through | Supplied next token | MTP steps | R ranks `url` / `SC` | P(`URL`) | P(`url`) | P(`SC`) |
|---|---|---:|---:|---:|---:|---:|
| 27756 `]` | newline | 4 | 73 / 714 | 98.90% | 0.73% | 0.20% |
| 27757 newline | indentation | 3 | 9 / 644 | 65.90% | 34.00% | 0.04% |
| 27758 indentation | ` if` | 2 | 11 / 118 | 28.19% | 0.22% | 71.02% |
| 27759 ` if` | ` _` | 1 | 9 / 21 | 11.03% | 0.22% | 88.18% |
| 27760 ` _` | — | main head | 16 / 2 | 0.09% | 1.59% | 98.22% |

The supplied token is the main head's greedy choice in each row. From ` if`, ` _` has 97.87% probability. I conditioned on the intermediate syntax and verified that every auxiliary argmax through ` _` matched it. A fifth step starting at `1` predicted ` url` instead of ` _`, so I excluded it. Replacing cached rows from each start onward, including overlapping pooled groups, with NaNs preserved all four forecasts. Reusing the first sparse selection instead of recomputing it makes the indentation row favor `URL` (56% vs 43% `SC`). **Newline to ` if`** is the defensible interval for the change. Multi-step estimates can vary slightly with batching.

The [extended drafts](forecast-extensions.csv) resolve the ambiguity in `URL`. From the newline it continues as `_URL_dangerous(tail`, an undefined spelling. Choosing lowercase yields `_url_dangerous(tail`. The early forecast is specific to the helper, with weak control of case. The [layer trajectory](forecast-lens.csv) fluctuates. At the indentation, `url` / `SC` rank 199 / 10 at layer 35 and 6 / 44 at 36. At ` if`, `url` outranks `SC` even at 38. This also happened for all 10 assistant-written `if _url` occurrences and 32 of 79 with neither name. Both nearby `SC` cases on lines 1501 and 1503 favored `SC` throughout the four auxiliary forecasts. [Matched ranks](forecast-controls.csv) · [Forecasts](forecast-mtp.csv) · [Sensitivity](forecast-mtp-edits.csv)

## What changes between the forecasts?

**Incoming state.** Start at the newline and replace the auxiliary state at the indentation with the backbone state for that same position. Keep the earlier auxiliary cache and next embeddings fixed. P(`SC`) moves from 0.04% to 71%. Swapping only stream 1 gives 19.8%, only stream 2 gives 10.5%, all except 1 gives 5.3%, and all except 2 gives 53.5%. Swapping the complete state only at ` if` gives 62.9%. The forecast depends on multiple streams. Reading stream 2 alone misses an important contribution from stream 1. [State swaps](forecast-handoff.csv)

**Retrieval.** Every last auxiliary query sees the same ` _` embedding. I exchanged attention writes at that query and recomputed the recipient's MoE and mixer. Giving the ` if` forecast the newline forecast's attention write changes P(`SC`) from 88.2% to 9.4%. The reverse raises it from 0.04% to 14.6%. No single transplanted head from the newline flips the ` if` forecast. Head 5 takes it to 53.1%, head 4 to 98.1%. Both the incoming state and what it retrieves matter. [Head and write swaps](forecast-cross.csv)

A key detail is that historical MTP row 27641 combines the backbone ` _` state on [line 1501](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1501) with the next embedding, `SC`. Row 27642 combines `SC` with `HEME`. Masking only the latter misses the strongest route. I removed rows just for the final auxiliary query from ` if` and renormalized attention.

| Rows blocked | Original mean attention | P(`url`) | P(`SC`) |
|---|---:|---:|---:|
| None | — | 0.22% | 88.18% |
| 27642 | 1.44% | 0.80% | 75.48% |
| 27641 | 26.23% | 57.59% | 18.20% |
| Both | 27.67% | 79.80% | 4.34% |
| Both plus the analogous pair on line 1503 | 31.92% | 98.44% | 0.03% |

The reverse dependency is striking. Removing the definition's two corresponding rows (27612–13) sends the **newline** forecast to 99.5% `SC`. It needs access to the definition even with the earlier stream-2 signal. [Row masks](forecast-keys.csv)

To test which part of row 27641 matters, I kept its original backbone state and changed the next embedding in just its key or value. With `url` in the key only, `SC` still wins at 84%. With `url` in the value only, lowercase `url` wins at 85%. With `event`, `has` or `norm` in the value only, `url` still wins at 45–59% and each substituted token gets under 1%. These artificial edits support competition between contextually plausible candidates. This resembles [induction](https://arxiv.org/abs/2209.11895), with the next token directly available in the MTP value. They do not establish a canonical two-head induction circuit in the backbone. [K/V swaps](forecast-values.csv)

## The backbone and the earlier revision

In backbone layer 35, ` if` assigns 4.37% mean attention to the earlier ` _` and 0.57% to `SC`. At ` _` these become 0.74% and 8.30%. Attention to the defining `url` also reaches 8.28%. Removing the earlier underscore from all direct sparse reads at ` if` reduces the main probability of ` _` from 97.9% to 62.3%. Conditional on supplying ` _`, the auxiliary forecast still gives `SC` 90.3%. Copying the common syntax and selecting the function are separable. [Attention](forecast-reads.csv) · [Direct effects](forecast-paths.csv)

The [earlier live edits](revisions.md#matched-edits) showed the initial proposal A on line 1290 competing with the revised B and C. Here, at the newline, removing direct backbone sparse reads of B and C lowers the three-step `url` minus `SC` logit gap from +6.73 to +4.97. Removing A leaves +6.70. Blocking A only in the final MTP query from ` if` moves P(`SC`) from 88.2% to 87.8%. The revised plan is accessible. The results give little support to a direct retrieval of A causing this particular reversal. Earlier indirect effects can still matter.

### Why a late mask is fragile

At ` _`, prevent backbone layer 35 from reading the earlier `SC` at 27642. With only layer 39's sparse query, gate, injection and the mixer responding, the `url` minus `SC` gap moves from −4.13 to +0.75. That reproduces the [earlier intervention](revisions.md#why-the-nearby-regex-matters). **It fails when more writes can respond.**

| Last recomputed layer | Gap if the change up through that layer is passed to the final mixer |
|---|---:|
| 35 including its MoE | −0.06 |
| 36 | −2.61 |
| 37 | −3.44 |
| 38 | −3.49 |
| 39 | −4.59 |

This [broader approximation](forecast_post.py) anchors changes to the replay and recomputes recurrent writes at 36–38, sparse attention at 39 and all five MoEs at this token. Fixing router weights also gives `SC` (−4.53). Blocking the same key at 35 and 39 gives −4.04 with rerouting. Earlier states, sparse selections and K/V stay fixed. The reconstructed baseline MLP input cosine exceeds 0.9999. Expert writes have cosines above 0.992 but 6–13% relative error using dequantized weights without runtime activation quantization. The robust observation is the loss of the flip. The small final difference from baseline has uncertain sign. [Sparse-only sweep](forecast-effect.csv) · [Downstream sweep](forecast-post.csv)

## A correction to test at ` if`

I implemented a prefix-only rule for this example. It uses the following information **before the main model reads the proposed underscore**.

1. Keep earlier forecasts if they correctly predicted the shared syntax through the proposed ` _`. Require agreement on the first name token at horizons three and four, ignoring case, and disagreement with the one-step forecast.
2. Check that the earlier token begins a unique preceding helper definition and the later token follows the same operator and underscore somewhere earlier. The prototype searches preceding `def` text. A real implementation should check scope, exact case, argument types and whether a self-call makes progress.
3. Re-evaluate the one-step draft without its strongest matching earlier MTP row, then without the adjacent pair. Require both to return the same correctly cased prefix for that helper. If confirmed, store the identifier at the operator. A decoder can constrain the name through the shared prefix, releasing it if syntax changes. Otherwise abstain.

[Both masked drafts](forecast-binding.csv) freely continue as `_url_dangerous(tail):` from ` if` plus the proposed underscore. Only the first auxiliary query was edited. The clean draft goes on to `_SCHEME_RE.match(tail) or`. The continuation beyond the name is exploratory. The implementation records the decision and tests drafts offline. Enforcing it during generation would change the decoding policy. Normal speculative verification can reject this candidate.

I scanned 4,636 assistant positions across ` if`, ` elif`, ` return`, ` and`, ` or` and ` not`, including cases where the next recorded token differs. The main head predicted ` _` at 172 positions, 104 had aligned three- and four-step forecasts, and two had a name conflict. Line 9280 had four possible `_is` definitions and the masked forecast still favored `has`. Only line 1511 triggered. Of 119 positions with a matching earlier row, blindly masking the strongest changed two choices. The other change displaced a legitimate repeated `_is_event(aname)` on [line 3684](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L3684). Separately, an unconditional sparse-only backbone mask on 168 assistant-written occurrences of operator plus underscore also disrupted `_event_attr_action` on line 8043. [Scan](forecast-scan.csv) · [Proposals](forecast-proposals.csv) · [Auxiliary test](forecast-verify.csv) · [Backbone comparison](forecast-gate.csv)

This rule was designed after seeing the failure. One trigger on one transcript cannot establish precision or benchmark improvement. The transferable hypothesis is to **preserve a verified symbol choice through shared syntax**. For training, supervise the same in-scope symbol from the operator and the shared prefix, with examples where nearby calls are distractors, examples requiring faithful repetition and examples with real plan changes. Score whole-call correctness and regressions on unseen tasks. A loss that forces every early guess to persist would preserve many mistakes.

## Reproduce

Run `python -B run_forecast.py` from this directory. It uses the [existing replay reader and local lens files](readouts.py), downloads checkpoint ranges into `.cache`, writes `forecast-*.csv` and runs [checks](forecast_checks.py) including prefix isolation. The [rollout](forecast_rollout.py), [source interventions](forecast_cross.py), [decision](forecast_rule.py) and [verification](forecast_verify.py) can also be inspected separately. CSV `gold` denotes the recorded token, including the mistake. Differences in batching and sparse selection can perturb scores. No live pod was needed for this follow-up.
