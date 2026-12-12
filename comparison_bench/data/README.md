# Pilot data

The 24 primary cases live in anchored/pilot_a.jsonl, anchored/pilot_b.jsonl and anchored/pilot_c.jsonl. The exploratory drafts in pilot_a.jsonl, pilot_b.jsonl and pilot_c.jsonl document the earlier, three-field version. The CLI defaults to the anchored cases.

The publication family field groups people and statistics by source product or methodological theme. Cases are intentionally selected. They are useful for protocol validation and error analysis, with a separately authored and grouped validation set needed for broader inference.

Every evidence item is a brief paraphrase with its official source URL. Figures and definitions are attributed to the organizations in those links. This repository contains no copies of full source publications. Individual source reuse terms apply to original material. [Statistics Canada](https://www.statcan.gc.ca/en/terms-conditions/open-licence) · [BLS](https://www.bls.gov/opub/copyright-information.htm) · [BEA](https://www.bea.gov/help/faq/147) · [Eurostat](https://ec.europa.eu/eurostat/help/copyright-notice) · [OECD](https://www.oecd.org/en/about/terms-conditions.html) · [ONS](https://www.ons.gov.uk/help/terms-conditions) · [BIS](https://www.bis.org/about/terms-conditions)

The evidence annotation is a set of required groups. A citation to one item in each group is sufficient. Optional supporting evidence can be cited without penalty. Extra candidate passages in distractors_a.jsonl and distractors_b_c.jsonl are source-grounded paraphrases of adjacent official context designed to exercise citation selection. They leave the verdict and authorized repair of the original case intact.

A numeric target states the requested quantity and its unit. Gold numbers and tolerances are decimal strings. A null gold number requests abstention for an uncomputable target. Cases without a declared numeric target do not require a numeric answer.

## Source vintages and access

- B01 refers to the Census Bureau's September 2025 release as originally published. The agency later corrected Supplemental Poverty Measure thresholds and estimates for 2019–2024. The case compares two poverty definitions in the original release. [Correction notice](https://cdn.www.census.gov/library/working-papers/2026/demo/sehsd-wp2026-17.html)
- B07 freezes the 2020–2024 QuickFacts median household income estimates for Washington County and Clackamas County, Oregon, as reviewed for this pilot on December 12–13, 2026. QuickFacts is a live view. The corresponding fixed ACS series is the 2024 five-year B19013 table for county codes 41067 and 41005. The benchmark intentionally supplies only the estimates. [ACS table variables](https://api.census.gov/data/2024/acs/acs5/groups/B19013.html) · [2024 ACS summary files](https://www.census.gov/programs-surveys/acs/data/summary-file.2024.html)
- Source URLs and reference answers provide audit provenance. Neither is passed to the model. For example, A04's BLS page has the annual average that the task's evidence packet deliberately withholds.
