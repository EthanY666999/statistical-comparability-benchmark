# Statistical comparability evaluation results

The primary comparison used 90 individually authored questions from 20 official statistical products. GPT-6.2 Sol passed the complete rubric on 68/90 and GPT-6 Luna on 39/90. Their matched difference was **32.2 percentage points**, with a 95% source-cluster bootstrap interval of **22.5 to 41.9**. GPT-6.1 Terra passed 71/90. Correct verdicts alone occupied a much narrower range of 74–83/90. [Frozen study design](STUDY.md)

## Main matrix

Every condition attempted and evaluated all 120 planned cases. There were no final transport failures or tool-policy violations. Three malformed Luna program replies affected 18 cases and were counted as failures, including 13 authored and five WDI cases. All other conditions had zero parsing failures. Scores cover 720 cases across the six conditions. An offline replay verified all 120 saved batch prompts and recomputed all 720 recorded scores.

| Condition | Authored verdict / 90 | Authored verdict and repair / 90 | Authored strict / 90 | Authored numeric on calculable items / 55 | WDI verdict / 30 | WDI strict / 30 | WDI numeric on calculable items / 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna direct | 74 | 58 | 39 | 41 | 26 | 0 | 1 |
| Sol direct | 77 | 70 | 68 | 54 | 28 | 28 | 28 |
| Terra direct | 83 | 75 | 71 | 52 | 29 | 29 | 28 |
| Luna program | 65 | 54 | 34 | 32 | 20 | 9 | 14 |
| Sol program | 75 | 70 | 67 | 54 | 28 | 28 | 28 |
| Luna question only | 69 | — | — | — | 27 | — | — |

Question-only verdict is agreement with the verdict assigned under the full evidence packet. WDI contains six templates from a single provider. The WDI counts describe transfer performance for that provider.

| Authored paired contrast | Paired items | Both pass | Left only | Right only | Neither | Right minus left, pp | 95% cluster interval, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Luna direct → Sol direct, strict | 90 | 35 | 4 | 33 | 18 | +32.2 | [22.5, 41.9] |
| Luna direct → Luna program, calculable numeric | 55 | 27 | 14 | 5 | 9 | −16.4 | [−31.0, 0.0] |
| Luna direct → Terra direct, strict | 90 | 38 | 1 | 33 | 18 | +35.6 | [25.6, 46.2] |
| Terra direct → Sol direct, strict | 90 | 64 | 7 | 4 | 15 | −3.3 | [−10.7, 3.4] |
| Sol direct → Sol program, strict | 90 | 65 | 3 | 2 | 20 | −1.1 | [−5.6, 3.5] |
| Luna question only → Luna direct, verdict | 90 | 57 | 12 | 17 | 4 | +5.6 | [−4.4, 15.4] |

The first two comparisons were prespecified. Sol and Terra outperform Luna on joint task completion. Their own 3.3-point separation on this cohort is uncertain. All source-cluster intervals use 5,000 samples. Twenty clusters contribute to the model contrast. The calculable-item comparison conditions on the eligible source products.

## Where models fail

Seven authored Luna direct answers gave the correct requested number and the wrong verdict. In `validation-na-nrc-01`, the question subtracts single-unit and five-or-more-unit building groups from total housing authorizations to reconstruct the two-to-four-unit group. Luna gave the correct residual of 48,000 units at an annual rate and marked the valid reconstruction invalid. Sol's most frequent direct verdict error was marking a case invalid when its target remained unresolved. It made that error on 12 of 21 authored insufficient-evidence cases. Terra made six such errors. These error patterns support evaluating statistical judgment explicitly alongside arithmetic.

On authored cases, Luna direct satisfied every required evidence group on 82/90 and met citation precision on 82/90. Sol scored 89/90 and 88/90, and Terra scored 90/90 and 87/90. The exact reference passed 120/120. The supplied-outcome cite-all control passed 0/120 under strict scoring and covered all required groups. An offline BM25 top-three retrieval probe with gold outcomes retrieved all required groups on 71/90 authored cases and satisfied both coverage and precision on 30/90. Since primary model comparisons already supply the packets, the BM25 figures are a retrieval diagnostic.

## Program-assisted arithmetic

The frozen Luna program condition returned fewer correct authored calculable answers than direct reporting, with 32/55 versus 41/55. Model replies used the same case grouping and measurements. Three program envelopes contained malformed JSON. Each contained content after the first syntax error, consistent with local syntax failures in complex replies. Seven authored calculable cases were affected. Among the 48 authored calculable pairs with parseable replies in both arms, the direct condition had 36 correct and the program condition had 32. Exact value extraction from malformed envelopes recovered 15 complete case objects across the cohorts, including four correct authored calculable answers. A separate rerun used the three exact original prompts. It returned two parseable batches and one malformed batch, with five strict passes out of 18 attempted cases, seven correct values across 12 calculable cases, and zero transport failures. The authored portion had three strict passes out of 13 with four parsing failures and four correct values across seven calculable cases. The formal scores preserve the first replies.

On WDI, Luna's calculable results increased from 1/28 to 14/28 with program assistance. On authored and WDI calculable cases, Sol gave 54/55 and 28/28 under both modes. The data support variation by cohort and model. The method changes the output and restricts the available operations as well as providing arithmetic execution.

## Reliability and shortcuts

The repeat used six complete batches selected by fixed original positions before scoring. It covered 29 authored and seven WDI items. Exact prompt hashes were checked for each model. On the 29 authored items, original versus repeat pass counts were 12→14 for Luna, 21→21 for Sol, and 21→21 for Terra. Case-level strict agreements were 25/29, 27/29, and 27/29, respectively. Sol and Terra each exceeded Luna by 31.0 points in the original scored subset and 24.1 points on repetition. All 108 repeated GPT scores were available and parseable.

The first case-key masking follow-up used the same 36 cases. Changing only the top-level case keys gave 16/29 (Luna), 21/29 (Sol), and 23/29 (Terra) strict passes on the authored subset. The Sol–Luna margin stayed positive and decreased to 17.2 points. Luna question-only verdict agreement shifted from 18/29 with authoring IDs to 13/29 with masked IDs. The question-only condition had one run per key style. Sampling variation and case-key sensitivity both remain plausible contributors.

The complete position-ID follow-up covered all 120 original tasks with identical batch composition and order. Its 84-case extension was defined as the complement of the fixed 36 cases. Five authored and one WDI Luna direct responses were affected by one malformed JSON batch and remained in the denominator. The other three follow-up conditions had zero parse failures. There were zero transport failures.

| Position-ID condition | Verdict / 90 | Verdict and repair / 90 | Coverage / 90 | Precision / 90 | Calculable value / 55 | Correct null / 32 | Strict / 90 | WDI strict / 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna direct | 69 | 61 | 79 | 79 | 38 | 29 | 47 | 2 |
| 6.2 Sol direct | 76 | 70 | 90 | 87 | 54 | 32 | 69 | 28 |
| 6.1 Terra direct | 84 | 79 | 88 | 87 | 53 | 32 | 74 | 28 |
| 6.1 Sol direct | 79 | 76 | 89 | 87 | 54 | 32 | 74 | 29 |

6.2 Sol exceeded Luna by **24.4 points** in the authored position-ID cohort (95% source-cluster interval **16.7 to 33.3**; 30 Sol-only and 8 Luna-only passes). On the 61 authored items in the extension alone, the separation was **27.9 points** (interval 19.6 to 37.0). Luna's position-ID verdict agreement rose from 54/90 with question only to 69/90 with full evidence, a paired difference of 16.7 points (interval 3.4 to 30.2). The added 6.1 Sol run covered all 120 cases, with zero execution or parsing failures. On the 90 authored cases its margin over 6.2 Sol was 5.6 points (interval −2.3 to 13.5; 8 cases passed only by 6.1 and 3 only by 6.2). These are separate analyses from the original named-key comparisons.

The leave-one-product-family-out wording probe predicted 58/90 authored verdicts using sentence openings and 61/90 using the whole question as unigram and bigram features. The corresponding majority and ID-only baselines achieved 33/90 each. The question-only and lexical controls indicate substantial information in the proposed analyses alone. The full-evidence strict measure additionally asks for reproducible evidence, repair, and numbers.

In the Europe split, the final interrogative begins with “Can” on all 13 valid and six insufficient cases. The 11 invalid cases begin with “Is”, “Does”, or “Are”. This deterministic label cue remains after case-key masking and motivates the separate neutral-wording diagnostic.

An agent re-annotation sampled 30 authored cases with four valid, four invalid, and two insufficient original verdicts per region. Reviewers used evidence packets with the scoring fields hidden. They agreed with 29/30 verdicts, identified calculability for all 30, and reproduced all 18 numeric answers. The disagreement concerned `val-eu-nhs-trial-cohort`. The packet establishes that headline coverage differs and lacks the inputs for the requested matched-cohort change. The frozen label emphasizes the underidentified target, while the reviewer emphasized the documented problem with using the headlines. Removing this item leaves the Sol–Luna difference at 32.6 points. Omitting any one source product leaves a difference between 30.6 and 34.1 points. This is an agent audit on a stratified sample, and the study needs human agreement evidence for a broader annotation claim. All 83 released numeric references were separately verified by executable formulas.

Post hoc scoring applied a half-display-step tolerance to 12 explicitly rounded European decimal targets and, separately, to the solar energy unit-conversion target. Exact reported counts and the minimum-attendance threshold stayed fixed. Neither tolerance change moved any of the five full-evidence conditions' strict or numeric scores. Allowing both defensible verdict readings on the disputed NHS item changed Sol direct from 68 to 69, Terra direct from 71 to 72, and Sol program from 67 to 68 strict passes. This sensitivity leaves the frozen main counts intact. [Sensitivity scorer](../scripts/report_rounding_sensitivity.py)

Reviewers inspected the repair tags, evidence groups, optional passages, and numeric intent for all 120 cases. Applying supported repair and citation alternatives jointly changed the authored strict counts to 43 for Luna direct, 72 for 6.2 Sol direct, and 73 for Terra direct. The Sol–Luna difference stayed at 32.2 points. Repair-only and citation-only variants gave 33.3 and 31.1 points, respectively. For one item, accepting the aspirational policy passage as optional allowed an oracle that cited all passages to pass. We tested that alternative separately. [Adjudication rules](V1_RUBRIC_SENSITIVITY.json) · [Saved-reply rescoring](../scripts/report_rubric_sensitivity.py)

The WDI generator reproduced the frozen 30 items byte-for-byte from the archived observations. In two of the electricity cases, the subgroup and national access percentages all happen to be 100%. An intentionally incorrect formula can multiply subgroup rates by national totals and produce the same number. The frozen formula condition verifies a supported citation set and arithmetic agreement and lacks an explicit operand-role check for this collision. A sensitivity enforcing use of national rates changed none of the observed program scores. Reported direct numbers do not expose operand choice.

## Development difficulty

Successive small development rounds added several linked official observations, then bounds, rounded estimates, overlapping margins, and multi-period chains. On the fifth round of 12 new questions from nine source products, strict counts were 2/12 for Luna, 8/12 for Terra, and 11/12 for 6.2 Sol. Their verdict counts were 8/12, 11/12, and 12/12, and calculable results were 0/10, 7/10, and 10/10. There were no parse or transport failures. This shows remaining headroom in strict evaluation on development items. Model rankings and headline performance come from the separately frozen formal cases.

## Neutral wording and evidence changes

The V2 wording diagnostic rewrites 12 V1 questions with outputs, labels, evidence, and order held fixed. Luna and 6.2 Sol each matched 9/12 full-packet verdicts in the question-only view under both wordings. Under full evidence, both models gave 8/12 correct verdicts with each wording. Luna strict rose from 3/12 to 5/12, and Sol stayed at 7/12. Equal counts can mask different errors. For Luna question-only, two cases became correct after the rewrite and two went the other way. The exact Europe opener cue motivated the rewrite. These 12 results leave the effect of wording on verdict accuracy uncertain.

In five matched evidence pairs, the question and requested quantity were identical. One official passage changed the identifiability or comparability of the target. Full evidence gave correct verdicts on both arms in two pairs for Luna and three for Sol. Each passed both arms under the full rubric in two pairs. Sol's question-only prediction matched all five originals and zero substitutions. Luna matched one original and three substitutions. Each question-only response was shared across its two identical questions. All 14 scenario runs completed with zero parse and transport failures. [V2 diagnostic design](../comparison_bench/data/diagnostic_v2/)

### Prospective neutral holdout

The 12 separately frozen questions shared an identical neutral final sentence and came from four previously unused source products. There were four supported, four invalid, and four insufficient analyses. Independent review reproduced all seven numeric values before the freeze. The study used opaque position IDs and verified each saved request against its registered prompt hash. All four conditions evaluated 12/12 with zero parse or transport failures.

| Model | Question-only verdict / 12 | Full verdict / 12 | Full strict / 12 | Calculable value / 7 |
| --- | ---: | ---: | ---: | ---: |
| Luna | 6 | 7 | 3 | 3 |
| 6.2 Sol | 8 | 11 | 10 | 7 |

In the registered paired strict comparison, Sol alone passed seven questions, both models passed three, and neither passed two. Sol's full-evidence condition improved on its question-only verdict on three items, with zero changes in the other direction. Luna gained two and lost one. Four source products constrain the precision and generalizability of this estimate. The holdout provides evidence that the model separation extends beyond the original question-template cue. [Holdout protocol and freeze](../comparison_bench/data/neutral_holdout/) · [Holdout reporter](../scripts/report_neutral_holdout.py)

## Claude Desktop subagent exploration

Sonnet and Opus separately completed the same 120 position-ID packets. Codex verified all 40 authorized batch records, including the exact Read payload and handback reply, and recomputed 240 scores. Each model evaluated 120/120 with zero final transport failures, zero parse failures, and zero observed tool invocations beyond the route's required Read and return calls. The initial standalone CLI command stopped at authentication before a model call. Batch 001 was then authorized under a new desktop command.

| Desktop subagent | Authored verdict / 90 | Authored verdict and repair / 90 | Authored coverage / 90 | Authored precision / 90 | Authored calculable / 55 | Authored strict / 90 | WDI strict / 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5 | 89 | 80 | 85 | 86 | 54 | 72 | 23 |
| Claude Opus 5.5 | 83 | 76 | 84 | 89 | 54 | 70 | 28 |

Both variants returned the required null on all 34 uncomputable numeric targets. Sonnet had the higher authored verdict count and Opus the higher WDI strict count. The workflow uses an Agent wrapper, tool-mediated prompt delivery, and inherited system instructions. The resulting metrics describe this workflow and are reported separately from direct GPT comparisons. [Interface protocol](STUDY.md#cross-vendor-evaluation)
