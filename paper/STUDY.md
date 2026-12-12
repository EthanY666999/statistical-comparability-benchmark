# When do official statistics support a proposed comparison?

This document records the frozen study design, corpus, analysis rules, and scoring controls for the statistical-comparability benchmark.

## Research question

An analyst can cite two accurate values and still misstate what their difference, ratio, or aggregation represents. A plausible calculation can mix incompatible populations, reporting vintages, rate bases, or denominators. We test whether a model can determine what a fixed packet of official evidence supports, cite the necessary passages, and carry out a repair or abstain when the target cannot be identified.

The benchmark contribution is the combination of downstream comparability judgments, passage-level evidence, actionable repairs, and numerical targets over official releases from multiple source products. The controlled setting supplies the evidence and assumes the quoted figures were transcribed correctly. This focuses the task on interpreting the published measures and executing the requested statistical operation. It builds on established work in official data access, numerical factuality, and program-assisted calculation.

## An example from the formal corpus

In `validation-na-bea-02`, the proposed calculation subtracts the October change in personal consumption expenditures from the change in disposable personal income and calls the result the change in personal saving. The October release gives increases of $200.5 billion in disposable personal income, $63.8 billion in consumption, and $69.3 billion in total personal outlays, all measured as differences of seasonally adjusted annual rates. The proposed calculation yields $136.7 billion. BEA's definition of personal saving requires total outlays, including interest and current transfer payments. Substituting total outlays yields $200.5 − $69.3 = $131.2 billion at annual rates. The gold verdict is **invalid**, the target remains calculable, and citations must cover the income change, the savings definition, and the total-outlays change. The savings rate is nearby but irrelevant evidence. [October 2026 BEA release](https://www.bea.gov/news/2026/personal-income-and-outlays-october-2026) · [BEA definitions and annual-rate convention](https://www.bea.gov/news/pio-release-additional-information)

## Related work

- **Statistical fidelity and semantic data access.** AI4OfficialStats implements deterministic audits of numerical, temporal, geographic, unit, transformation, and provenance fidelity. FRED-SemBench evaluates whether systems map user intent to the right economic series, transformation, and coverage, separating retrieval failures from semantic data-access failures. The present study supplies a fixed packet and asks whether the requested inference follows from jointly interpreting its observations and methodology. [AI4OfficialStats manual](https://cran.r-project.org/web/packages/AI4OfficialStats/AI4OfficialStats.pdf) · [FRED-SemBench](https://aclanthology.org/2026.finnlp-1.19/)
- **Evidence-based factuality.** DeepFact builds auditable factuality assessments for deep-research reports. The unit here is a single proposed statistical operation with specified interpretation and a finite set of sufficient passages. [DeepFact](https://aclanthology.org/2026.acl-long.1586/)
- **Program-assisted reasoning.** PAL established executing model-generated programs to solve reasoning problems. The program condition here measures performance under an existing computation strategy with a narrow grammar, explicit measurement identifiers, and passage provenance. Arithmetic execution is a comparison condition. [PAL](https://proceedings.mlr.press/v202/gao23f.html)

## Corpus and freeze

The local freeze was written on 12 December 2026 at 16:59:37 UTC, before the formal model runs. It records SHA-256 fingerprints of the corpus, development inputs, scoring code, and runner, alongside the two prespecified primary contrasts and evaluation conditions. The archived copy expresses local paths relative to the project root. [Formal freeze manifest](FORMAL_FREEZE.json)

| Cohort | Cases | Valid | Invalid | Insufficient | Numeric targets | Calculable targets | Product families |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Individually drafted, primary | 90 | 35 | 34 | 21 | 87 | 55 | 20 |
| World Development Indicators, transfer | 30 | 12 | 16 | 2 | 30 | 28 | 6 |
| Total | 120 | 47 | 50 | 23 | 117 | 83 | 26 |

The primary cohort contains 30 European, 30 North American, and 30 international cases. Research agents drafted the cases individually from official documents and tables. The corpus underwent automated consistency checks and sampled independent source and arithmetic review. Excerpts are short paraphrases or descriptions of table entries. A measurement catalog records the source passage, decimal value, unit, and quantity represented. It may include published limits or projections when the task calls for them. Case records retain a rationale and supported repair classes. A same-product or nearby passage can accompany the necessary evidence and remain irrelevant to the specific claim.

The transfer cohort is generated with six template families using archived responses from 13 World Bank indicator series. Source metadata and the released observations remain traceable. For inference, all 30 WDI items count as one provider cluster. The primary cohort contains 20 clusters. The full corpus is 26 named families and 21 inference clusters. [World Bank Indicators API](https://datahelpdesk.worldbank.org/knowledgebase/articles/898599-indicator-api-queries) · [WDI generator](../scripts/build_wdi_validation.py)

Development used a 24-case anchored pilot, a matched 12-case comparison across model conditions, a 12-case measurement-catalog development evaluation, and a six-case harder development set. They informed protocol and difficulty choices and are excluded from formal estimates. The freeze checks for overlap of named source-product families against the supplied development files. This is a product-family split. Several institutions and statistical concepts occur across multiple products. [Development protocol](../comparison_bench/PROTOCOL.md) · [Pilot data notes](../comparison_bench/data/README.md)

## Task and conditions

Each full-evidence condition receives the same proposed operation or interpretation, passages, and measurement catalog. Passage and measurement aliases are locally defined and ordered using hashes. The prompt excludes the original URLs, reference answers, and annotation notes and requires use of the supplied evidence without external tools. The original batched protocol included the authoring case IDs as response keys. A follow-up replaces those keys with positional aliases while preserving the case packets and evidence ordering. A result is requested only for a declared numeric target. The verdict is **valid** when the proposed inference is supported, **invalid** when its stated interpretation or operation is inappropriate, and **insufficient** when the packet leaves the inference unresolved. Some invalid cases have a fully supported correction and others have a null result. This separates a verdict on the proposed calculation from whether the requested quantity can be recovered.

The direct condition asks for a verdict, evidence IDs, repair class, and a JSON number or null when applicable. The program condition replaces the numeric response with a bounded expression or null. The fixed interpreter uses Decimal arithmetic and permits basic arithmetic, minimum and maximum, absolute value, rounding, ceiling, and floor, with whitelisted constants, input references, and size limits. The model chooses the calculation and its inputs. The scorer checks that all referenced measurements originate in cited passages. [Task renderer](../comparison_bench/dataset.py) · [Formula grammar](../comparison_bench/formula.py)

| Comparison role | Conditions |
| --- | --- |
| Prespecified model contrast | Sol direct vs. Luna direct |
| Prespecified method contrast | Luna program vs. Luna direct |
| Additional GPT analyses | Terra direct and Sol program |
| Question-only control | Luna predicts the full-packet verdict from the question alone |
| Deterministic controls | Reference answer and cite-all, both supplied gold outcomes |

The frozen provider identifiers are `gpt-6-luna`, `gpt-6.1-terra`, and `gpt-6.2-sol`. Formal runs use order seed `20261213`, six cases per batch, and the requested low reasoning configuration. Model conditions share cases and batch order. Cross-vendor experiments are a separate phase. The manifest retains the local checkpoint specified for a previously proposed secondary comparison.

## Outcomes and prespecified analysis

A strict full-packet pass requires all applicable checks on the same case.

1. **Response format and verdict.** The answer has the specified fields and a valid, correct verdict.
2. **Repair.** The action matches the primary repair or a documented equivalent. The repair space includes aligning definitions or statistical basis, converting units, correcting the operation, using a published aggregate, seeking metadata, and leaving a supported operation as given.
3. **Evidence sufficiency and precision.** At least one cited passage hits each required evidence group. Citations are nonempty, unique, and inside the union of required alternatives and explicitly optional evidence. A relevant distractor outside that union fails citation precision.
4. **Numeric result.** A result matches if the absolute difference from the annotated Decimal target is at most the case tolerance, in the requested unit. A declared but uncomputable target requires null. Program strict additionally requires a valid expression and evidence provenance for every referenced input.

The primary model estimand is the paired **Sol direct minus Luna direct** difference in strict pass rate across the authored cohort. The primary method estimand is the paired **Luna program minus Luna direct** difference in numerical correctness on the 55 authored calculable targets, using the same numeric tolerance per case. It measures value accuracy. Formula validity, input citation provenance, and joint task success provide complementary outcomes.

Report matched counts for both-correct, left-only, right-only, and neither-correct cases. The frozen comparison code excludes missing pairs and pairs containing execution errors from paired estimates and reports both counts separately. The run summaries also give outcomes over evaluated cases and over planned coverage. A malformed response received from the model is a model error. Provider or runner execution errors and unattempted cases remain visible. Use the frozen 5,000-resample percentile interval over source clusters with seed 113. Report any exact paired McNemar result as unadjusted and descriptive. The WDI-only analysis pools the provider into one cluster and therefore has no cluster-bootstrap interval. [Analysis code](../comparison_bench/study.py) · [Metrics](../comparison_bench/metrics.py)

## Results reporting structure

The deterministic reference passed 120/120 direct checks. The cite-all control was supplied the correct verdict, repair, and number or null, with every passage cited. It reached 100% required-group recall and failed citation precision and strict scoring on all 120 cases. These checks establish that the implementation accepts the reference outputs and rejects indiscriminate citation even with correct outcomes.

The [results report](RESULTS.md) presents the following outcomes.

1. **Execution and coverage.** Report planned, attempted, evaluated, parse-failed, and execution-failed cases, with run identifiers and observed resource use.
2. **Primary contrasts.** Give authored-cohort absolute rates, paired differences, discordant counts, denominators, and source-cluster intervals.
3. **Diagnostic outcomes.** Show verdict, verdict plus repair, citation recall and precision, all-target numeric accuracy, calculable-only accuracy, and correct abstention among null targets. Present program validity and provenance alongside numeric correctness. Report the question-only control as agreement with the full-evidence verdict.
4. **Secondary and transfer analysis.** Show additional model conditions and the WDI cohort separately, with denominator and completion status. Inspect representative semantic, numeric, and citation failures. Label analyses selected after observing outcomes as exploratory.

## Limitations and reproducibility

The authored cases were selected for construct coverage and come from a limited set of public agencies and statistical products. Results characterize the frozen evaluation rather than estimating the prevalence of statistical errors in deployed systems. The named-family split controls reuse of those product labels. Shared agency conventions, public source exposure during pretraining, question cues, and language-model-assisted drafting remain possible sources of dependence. Source checks were performed on cases, with sampled independent checks. A comprehensive inter-annotator agreement estimate is absent.

The exact scorer enforces an adjudicated evidence and repair vocabulary. An unannotated, defensible citation or repair can count as an error. Program mode additionally changes the response format and constrains expression choice. The grammar has finite operator support. For example, the BLS de-annualization case requires a fourth root for direct evaluation and a suitable approximation within the permitted operations for program evaluation. A numeric gap can reflect expression representability, evidence interpretation, or operand selection. Local and hosted systems can also differ in execution settings and throughput.

To reproduce evaluation, use the released JSONL and verify the fingerprints in the [freeze manifest](FORMAL_FREEZE.json). The released packets contain the exact observations used by the models, and the [WDI generator](../scripts/build_wdi_validation.py) records how the archived API responses were transformed. Live WDI revisions can change a fresh download. The [repository commands](../README.md) specify validation, per-condition execution, and paired scoring. The raw model requests, responses, private development materials, and original WDI snapshots are retained locally. The released formulas support an exact deterministic audit of numeric targets. [Executable numeric references](../comparison_bench/data/witnesses/)

## Cross-vendor evaluation

The position-ID direct protocol is exported as version `scb-120-v1.0.0-opaque-direct`. Its 20 published prompts each cover the same six frozen positions as the GPT matrix. Commands authorize explicit model and batch IDs. We verify each reply against its command, prompt digest, archived provider record, and frozen scoring map. A returned malformed response counts as a parsing failure. Infrastructure retries retain all attempt records and use the first returned reply for scoring.

The Claude Desktop subagent condition starts a fresh Agent tool invocation per batch. A fixed wrapper instructs it to read the frozen prompt once and return the JSON through SubagentHandback. The raw transcript can establish the effective model ID, observed tool discipline, retrieved prompt, and returned answer. The interface inherits system instructions and makes some inference settings unavailable for verification. Its per-batch tooling and prompt delivery differ from the direct GPT runner. We therefore report Claude Desktop counts under the exploratory interface with the shared frozen rubric. The primary GPT contrasts retain their prespecified scope.
