# Neutral wording source-product holdout

This 12-case holdout supplements the frozen V1 validation set and the V2 wording and evidence diagnostics. Its units are 12 new cases from four official data products. Each product contributes one supported analysis, one demonstrably invalid operation, and one analysis whose result is underidentified by the evidence packet. An independent reviewer reproduced all seven numeric targets before the freeze. Two wording and citation clarifications were incorporated before scoring. [Freeze and registered comparisons](freeze.json) · [Case packets](cases.jsonl)

## Protocol

- Each question specifies the proposed operation and ends with the same sentence, “Does the evidence support the specified analysis?” The numeric target supplies the requested quantity, unit and precision where needed. Questions for all three verdicts describe an operation, including the analysis the missing joint data would support.
- Grade compatibility against the given packet. Use `invalid` when a submitted operation demonstrably computes a different quantity. Use `insufficient` when the stated operation is suitable but the comparable inputs are underidentified. Report a repaired value on invalid cases where one is supported. The unmatched municipal-waste residual has an invalid operation and a null result.
- Each evidence group requires one citation, and relevant supplemental citations are optional. Every packet contains at least one unrelated observation from the same product. Evidence snippets paraphrase public sources and all listed measurements are published observations. The supplied passages were written for these cases. Evaluate with the existing full and question-only views, using the same per-condition settings within any future registered comparison.
- Source holdout is at the data-product level. The V1, development and V2 diagnostic inventories were checked for product and family overlap. Eurostat and the Federal Reserve also publish other products used in earlier sets. The pack has four source products and three cases per product, so source-level generalization and precision would be limited in any analysis of these 12 cases alone.
- Pass `--opaque-case-ids` for every evaluation. The private authoring IDs encode case order within each product, and both views use exactly the same randomized batch order. Report matched outcomes in both views. Some proposed operations disclose enough arithmetic structure to allow a reasoned question-only prediction. The common final sentence removes one source of phrasing variation.

## Sources and evidence

| Cases | Source product | Decisive evidence |
| --- | --- | --- |
| nh-01–03 | The ABS *Regional Population, 2024–25* capital-city table, population components table and methodology. [Release](https://www.abs.gov.au/statistics/people/population/regional-population/2024-25) and [methodology](https://www.abs.gov.au/methodologies/regional-population-methodology/2024-25). | Opening population reconstructed from the stock and change. Net migration leaves the direction-specific gross flow open. |
| nh-04–06 | Eurostat municipal waste joint-questionnaire series `env_wasmun`, using `EU27_2020`, 2024 and `THS_T`. [Filtered API](https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/env_wasmun?lang=en&geo=EU27_2020&time=2024&unit=THS_T) and [scope and treatment definitions](https://ec.europa.eu/eurostat/statistics-explained/index.php?title=Municipal_waste_statistics). | The energy-recovery component and combined category give the share. The treatment gap confounds multiple sources of difference. Municipal totals lack the household origin by treatment split. |
| nh-07–09 | Swiss FSO HESTA final annual release, February 25, 2026, pages 1–3, and the indicator metadata. [Release](https://dam-api.bfs.admin.ch/hub/api/dam/assets/36398306/master), [occupancy denominators](https://www.pxweb.bfs.admin.ch/pxweb/en/px-x-1003020000_202/-/px-x-1003020000_202.px/), and [residence terminology](https://www.swissstats.bfs.admin.ch/data/webviewer/appId/ch.admin.bfs.swissstat/article/issue201010741800-10/package). | Reconstruct both initial month values at displayed precision. Bed occupancy divides different quantities from room occupancy. A nationwide origin margin cannot identify the regional origin contribution. |
| nh-10–12 | Federal Reserve Payments Study initial CY 2024 national results and comparison columns, Table 1 and its notes. [FRPS top-line data](https://www.federalreserve.gov/paymentsystems/frps_cy2015_24_topline.htm). | Pool values and counts at each year’s basis. Converted checks overlap the written-check and ACH categories. The published debit and total counts do not identify both consumer-specific counts. |

## Numeric cross-check

Seven targets have a calculable value. For all percentage targets, 100 converts a fraction to percent or percentage points. Tolerances equal half a unit at the requested precision. Each formula below was recomputed with decimal arithmetic.

| ID | Calculation | Result |
| --- | --- | --- |
| nh-01 | 100 × (78,403 + 81,168) ÷ (5,638,830 − 75,230 + 5,435,590 − 105,030) | 1.46 percentage points |
| nh-02 | 100 × 58,088 ÷ (2,452,765 − 58,088) | 2.43% |
| nh-04 | 100 × 59,811 ÷ 60,763 | 98.43% |
| nh-07 | 100 × [(2,375,671 + 3,563,277) ÷ (2,375,671 ÷ 0.993 + 3,563,277 ÷ 1.068) − 1] | 3.67% |
| nh-08 | 56.8 − 1.7 | 55.1% |
| nh-10 | 1,000 × [(36.80 + 24.45) ÷ (22.4 + 9.2) − (31.28 + 26.37) ÷ (19.1 + 11.0)] | $23.01 per payment |
| nh-11 | 39.7 + 9.2 | 48.9 billion payments |
