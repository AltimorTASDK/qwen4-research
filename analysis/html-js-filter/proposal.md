# How the abandoned proposal influences the next check

**The old label “scheme” biases the later lookup of a name.** In synthetic repeated drafts, much of this effect passes through the recurrent inputs on the newline, indentation and ` if` before ` _`. At the underscore, layer 39 heads 3 and 14 shift retrieval between the helper definition and regex calls. Head 5 pushes the other way. A direct read of the old proposal at the underscore explains little of the difference.

There are two separate comparisons. The first reproduces the original competition between a whole helper and two regexes sharing their first name token. The second gives each regex its own name so we can see which one an earlier noun selects. These decisions involve different head-level effects.

[Methods and reproducibility](proposal-methods.md) · [Feature map](../qwen4/README.md) · [Original revision study](revisions.md) · [What happens after the first guard](roles.md)

## What survived the revision?

On [line 1290](../../transcripts/base/terminal-bench-4.1/html-js-filter/trajectory.txt#L1290), proposal A says that the remainder starts with a dangerous scheme. B and C subsequently apply the full predicate to the remainder. The original matched edit replaced seven tokens ending in “dangerous scheme.” with “, handle the rest as well.” The average change toward `url` over `SC` was +2.47 logits. Blocking the seven tokens only at the underscore with updated sparse queries suggested +0.11. Those experiments changed different things.

The new tests vary the seven-token ending in synthetic classifiers. All other tokens are fixed within a pair, including both revisions, code examples and the final `if _`. Values are changes in the enclosing helper's margin over the regex, in logits. Positive means the edited A favors the helper more. **Each column has eight matched comparisons.** The short and long panels vary the names. The last column keeps `url` and `SCHEME` fixed and varies context with a prior draft of the same code.

| Edit to A | Short | Long | Same names and prior draft |
|---|---:|---:|---:|
| Original generic replacement | +1.45 | +1.77 | +1.23 |
| Generic replacement retaining “and” | +1.75 | +1.88 | +0.91 |
| “and rest needs a closer look” | +0.88 | +1.16 | +0.80 |
| “starts with” → “has a” | −0.25 | −0.20 | 0.00 |
| Change only the noun to a different label | +0.86 | +0.98 | +1.11 |

[Strict-prefix contrasts](proposal-prefix-effects.csv) · [Same-name contexts](proposal-url-summary.csv)

The word “dangerous” itself can favor reuse. Substituting “known” moved the helper margin by −1.13 short and −0.72 long. Changing only the conjunction to a comma moved it +0.36 and +0.22. A single lexical explanation for the entire seven-token difference would miss these contributions.

**Context is consequential.** With the exact names and no prior draft, the generic replacement averaged only +0.14. A draft with the same regex and a different helper gave −0.06. The same-name draft gave +1.23, positive in seven of eight contexts. Prior drafts change text and sometimes length. These are sensitivity checks. A generic early suggestion is insufficient to predict failure in an arbitrary program.

With the same-name draft, the top prediction after ` _` was `SC` in four of eight narrow cases. The generic edit switched all four to `url`. The single-word edit “scheme” → “tag” switched three of the four. In all cases the model was given the underscore. This does not measure whether it would have written the same preceding code unaided. [Predictions](proposal-url.csv)

In a separate set of short classifiers, the two revisions following A mattered. Changing “scheme” or its equivalent to a different label moved the helper gap only +0.11 on average. Putting both revisions **before** A increased this to +2.42. Giving the regex the new label reversed the effect to −1.34. An explicit instruction to ignore the earlier idea left +0.14, and explicitly requesting recursion gave −0.06. These comparisons vary wording or position between panels. They show dependence on the relationship between text and code, without establishing a dedicated cancellation mechanism. [Core generator](proposal_cases.py) · [Strict results](proposal-prefix-effects.csv)

## The causal route with the original initials

Use the same eight repeated-draft contexts. Change a specified internal state in each direction and orient both changes toward generic wording. The first column compares narrow wording to the seven-token control. The second changes only “scheme” to “tag”. A source swap changes the inputs that a position sends to the sequence mixers. A direct read holds the other senders fixed. A released swap allows later positions to acquire new representations.

| Intervention | Generic | Different noun |
|---|---:|---:|
| Actual prompt change | +1.23 | +1.11 |
| Only A's seven positions can send changed inputs to ` _` | −0.05 | −0.06 |
| Only the noun can send changed inputs to ` _` | −0.02 | −0.18 |
| Release later computation after swapping the noun | +1.14 | +0.77 |
| Same swap, hold the three positions preceding ` _` fixed | +0.23 | −0.07 |
| Transfer only those three positions into ` _` | +1.20 | +1.11 |
| Same three positions, recurrent layers only | +1.16 | +1.14 |
| Same three positions, sparse layers only | −0.03 | −0.08 |

[Paired transfer results](proposal-urlpaths-summary.csv) · [Every intervention](proposal-urlpaths.csv)

The noun slot contains the contextual state at ` scheme` versus ` well` in the generic comparison. Changing only the noun is a cleaner test of label identity. A separate short panel across eight families supports the slot localization. Swapping just that slot with later computation released moves the gap +1.32 against +1.45 for the whole change. Swapping all the early senders **except** the noun gives +0.13. Swapping just the two operation-word positions gives −0.07. These are interventions on states with contextual information, so the noun slot need not encode only the word. [Early sender controls](proposal-extra-summary.csv)

In the repeated-draft setting, transferring attention outputs on the newline and indentation alone gives +1.04, ` if` alone +0.01 and all three +1.11. Transferring the raw sparse queries at ` _` gives +1.15. This last intervention copies an already computed choice signal. It does not locate the earlier source. In the broader short panel, the three preceding positions give +0.91 through recurrent inputs and −0.02 through sparse inputs. In the long panel these estimates are +1.48 and −0.09. [Across-name validation](proposal-validate-summary.csv)

### Interrupting the path from A

Keep the noun swap active and restore particular parts of the recipient's computation. This tests whether the earlier word actually uses the route suggested by the separate transfer experiments.

| What is restored during the noun swap | Generic | Different noun |
|---|---:|---:|
| Nothing beyond the early controls | +1.14 | +0.77 |
| Sparse inputs on the three preceding tokens | +1.23 | +0.79 |
| Recurrent inputs on the three preceding tokens | +0.22 | −0.03 |
| Recurrent inputs on the indentation token alone | +0.52 | +0.14 |
| Recurrent inputs on ` if` alone | +1.15 | +0.55 |
| Recurrent inputs on all three, layers 20–38 only | +0.34 | −0.06 |
| Sparse inputs at ` _`, layers 27, 31, 35 and 39 | +0.12 | −0.06 |

The strongest single local intervention here is on the indentation token. The effect is distributed over layers. Holding back the recurrent inputs through layer 19 still leaves +1.21 and +0.83. Restoring gated writes on the three preceding tokens in layers 16–23 leaves +0.48 and +0.23. The later sparse computation at the underscore is sensitive to the resulting state. Its input includes the query, gate, key and value. [Sequential interventions](proposal-chain-summary.csv)

In 32 directional tests, restoring every gated attention output at ` _` left a mean absolute difference of 0.13 logits, at most 0.25. The residual reproduced exactly. Extending the restore to include the preceding three tokens did not remove it. Restoring the entire sequence did. This leaves a small effect outside the isolated outputs that these tests do not explain. Treat small margins as uncertain. [Restore controls](proposal-null-summary.csv)

### Which heads use the earlier signal?

First, transfer the three preceding positions' recurrent inputs while holding all other earlier senders fixed. In contexts 0–3 we screened all 16 heads in layer 39 by restoring one gated head output at a time. Independently, we transferred each raw query from the clean alternate prompt. H3 and H14 favored the helper under both edits. H5 opposed them. We then tested these heads in contexts 4–7. [Discovery](proposal-exit-summary.csv) · [Held-out contexts](proposal-confirm-summary.csv)

| Intervention at ` _` in the four held-out contexts | Generic | Different noun |
|---|---:|---:|
| Transfer preceding recurrent inputs | +1.30 | +1.19 |
| Same transfer, restore H3 and H14 at L39 | +0.27 | +0.11 |
| Same transfer, restore the other 14 heads at L39 | +1.16 | +1.34 |
| Same transfer, restore H5 alone at L39 | +1.50 | +1.56 |
| Independently transfer just the L39 H3 and H14 queries | +1.00 | +1.22 |
| Transfer just their gates | −0.06 | +0.08 |
| Transfer just H5's query | −0.41 | −0.47 |

What moved in the clean prompts? On replacing “scheme” with “tag”, H3's mean attention on `url` in the current definition rose from 34% to 63%. Attention on `SC` in the first guard fell from 28% to 7%. H14 gave the first guard 48% before the edit and 10% after. Its attention to `url` across both definitions rose from 38% to 84%. These are the **name tokens after** earlier underscores. The underscore rows themselves received little attention. H5 also read the helper more often after the edit, even though its query transfer had the opposite effect on the logit gap. Attention mass alone does not determine the sign. [Reconstructed attention](proposal-reads-summary.csv)

**For example, in context 4**, the initial `url` minus `SC` gap was −0.875. Transferring just the two queries from the “tag” version gave +1.50 and flipped the top token to `url`. Transferring just the gates left −0.625. Transferring H5's query alone gave −2.00. These are final gaps for one direction. The table gives changes averaged over both directions. [Intervention records](proposal-confirm.csv)

### Do the noun, preceding tokens and heads belong to one path?

Keep the same noun swap active throughout. Restore the recurrent inputs at the three preceding positions, the H3 and H14 outputs at the underscore, or both. These are paired interventions across all eight contexts, including the discovery cases.

| What is restored | Generic | Different noun |
|---|---:|---:|
| Neither | +1.141 | +0.766 |
| Preceding recurrent inputs | +0.219 | −0.031 |
| L39 H3 and H14 outputs | +0.313 | +0.094 |
| Both | 0.000 | −0.055 |
| Interaction | **+0.609** | **+0.648** |

For the one-word edit, restoring H3 and H14 removes 0.672 logits while the recurrent path is open, but only 0.023 once it is held fixed. The interaction is the difference between those two effects. It is positive in seven of eight contexts for each edit. This connects the earlier noun, the recurrent signal and the two readouts. Interacting paths and downstream nonlinearities make a unique percentage attribution inappropriate. The intervening computation from the noun into the indentation is still only partly localized. [By context](proposal-interaction.csv) · [Summary](proposal-interaction-summary.csv) · [All joint controls](proposal-joint-summary.csv)

### Comparison to the recorded failure

At the [original underscore](forecast-reads.csv) on line 1511, H14 gave the first call's `SC` 70.7% attention. Even the L39 head that read A most strongly gave it only 0.55%. An earlier [replay intervention](address_backbone.py) steered each L39 query toward the helper's key and away from that first regex key using its nonrotating dimensions. The table compares its smallest tested strength with clean query transfers in the synthetic cases.

| Head | Original replay steering | Synthetic “scheme” → “tag”, contexts 0–3 | Same edit, contexts 4–7 |
|---|---:|---:|---:|
| H3 | +0.57 | +0.31 | +0.48 |
| H14 | +0.58 | +0.41 | +0.64 |
| H5 | −0.81 | −0.52 | −0.47 |

Across all 16 heads, the correlation of their effects in the original steering sweep with the synthetic noun swap was 0.68–0.80 over the four tested strengths. Excluding these three heads reduced it to 0.36–0.44. For the generic edit the ranges were 0.81–0.89 and 0.74–0.77. Only contexts 0–3 have a full head sweep. This supports similar downstream sensitivity. Steering the original query bypasses A, so this comparison cannot establish how A affected the original query. [Per-head comparison](proposal-replay.csv) · [Correlations](proposal-replay-summary.csv)

## Why a noun can select a method even when the operation changes

Assign distinct names to the two regexes. Cross the names with `.match` versus `.search`, and reverse the order of their calls. The measure is now the change in **match-name minus search-name** when the noun in A changes from naming the search pattern to naming the match pattern. The method words and the code stay fixed within a pair.

| Wording before the noun | Match called first | Search called first |
|---|---:|---:|
| starts with | +4.16 | +4.66 |
| ends with | +3.70 | +4.29 |
| has a | +4.23 | +4.65 |

All six means have the same sign in all eight families after balancing the two assignments. This is a strong lexical association across operation descriptions. The original shared `SC` token does not distinguish the two regexes. [Strict-prefix data](proposal-prefix.csv)

### Key and value interventions

During discovery, replacing the noun's values at the underscore moved the lexical margin by +0.68, versus +0.12 for its keys. At the earlier calls, changing keys gave +1.03 and values −0.01. For confirmation, use families 4–7, change their name assignments and include both call orders. The following values average paired transfers in both directions. [Discovery](proposal-lexroutes-summary.csv) · [Head scan](proposal-lexheads-summary.csv) · [Confirmation](proposal-lexvalid-summary.csv)

| Source at which K or V changes | Starts with K | Starts with V | Has a K | Has a V |
|---|---:|---:|---:|---:|
| Noun in A | +0.07 | +0.66 | +0.14 | +0.63 |
| Definitions and helper header | +1.38 | −0.16 | +1.69 | −0.29 |
| Earlier guards | +0.75 | −0.15 | +0.73 | −0.03 |

- **L31H5** carries the earlier noun's value. With “starts with”, changing that value in layer 31 gives +0.46. Keeping only H5's changed output gives +0.48. Restoring H5 gives +0.09. With “has a”, the isolated effect is +0.36.
- **L35H7** responds to the changed key representations of later code. Isolating H7 gives +0.57 for the definition region and +0.22 for calls. Changing their values through H7 gives −0.04 and +0.00. Under “has a”, the key effects are +0.67 and +0.21.
- Restoring every head at the intervened layer gave zero mean transfer in each confirmation control. The head effects overlap. The key interventions change how readily the query can retrieve code, even with the spelling carried by the values held fixed.

In the [original layer measurements](revision-layers.csv), L31H5 gives A's seven tokens 25.4% attention at the underscore, peaking on “dangerous”. The direct helper-margin effect there is small. The controlled result identifies one use of that head when names are distinguishable. It does not prove this head alone caused the original mistake.

## Limits

All interventions here use synthetic inputs on the same checkpoint. The original 27,761-token prefix has the earlier text edit and reconstructed path results. An exact native path for that one prefix remains unverified. The new tests separate a cause of **name competition** from the later decision to stop. Under the same seven-token edit the mean change toward dedenting after the first guard was +0.20 logits short and +0.25 long. That direction does not support blaming A for the omitted follow-up guard. [Stop scores](proposal-effects.csv)

Strict scores end on the underscore. In the short aligned controls, replaying identical inputs and changing later tokens at fixed length left the earlier gap unchanged. Changing the sequence length could shift it. Repeating identical long inputs changed the gap by 0.70 logits on average at the strict boundary. Small long-context effects should be treated cautiously. [Repeat controls](proposal-repeat-summary.csv) · [Length controls](proposal-length-summary.csv)

A repair evaluated only by masking direct reads of A would miss most of the transfer observed here. A useful evaluation should check the complete set of rules after changing the old label and after renaming or reordering earlier calls. It should include cases where the first regex really is wanted. The experiments do not establish that removing the noun signal globally would improve the model.
