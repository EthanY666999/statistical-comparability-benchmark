# V2 pilot for question cues and evidence dependence

This pilot tests two mechanisms that can produce high question-only accuracy. A question can reveal a likely label through its wording, or it can specify a statistical operation whose validity a reviewer can partly predict from general knowledge. The study holds the operation fixed when changing phrasing and holds the entire question fixed when changing decisive evidence.

## Wording contrast

`wording_original.jsonl` freezes the original questions for 12 Europe validation items. `wording_neutral.jsonl` rewrites only the question. Both versions retain the case ID, the proposed statistical operation wherever the original specified one, the requested quantity, every source passage and measurement, and all gold fields. An offline check verifies that each row differs in exactly the question field. The selection has one valid, one invalid, and one insufficient item within each of four product families. Selection used source and label strata, without inspecting model predictions.

Evaluate both wording versions with excerpts withheld and with full packets. Report the within-item change in verdict accuracy under each visibility condition. For the full condition also report strict accuracy, citation precision and recall, repair accuracy, and numeric correctness. The difference between the two wording effects is an exploratory diagnostic of sensitivity to cues. The standardized question still communicates the substantive method, so a high question-only result remains compatible with accurate general statistical reasoning.

## Matched evidence contrast

`pairs_original.jsonl` and `pairs_substitution.jsonl` contain five separate pairs. The arms share the same question, numeric target, case ID, evidence slot IDs, and measurement slot IDs. Each substitution replaces exactly one official excerpt with another genuine official observation, changes only its corresponding value or scope metadata, and records the change in `manifest.json`. The substitutions take four cases from valid to insufficient by replacing a necessary level, count, or change with a statistic from the wrong period, unit, or scope. In the fifth, the published count changes from an all-department subtotal meeting the four-hour criterion to all attendances, so subtracting the two qualifying department counts becomes invalid. No value is presented as published for a scope its source did not cover.

Run each arm as a separate input file. Their shared IDs preserve alias placement and prompt structure while allowing results to be joined by case ID. Use single-item batches and opaque case IDs for the pilot, hold the model and settings fixed, and counterbalance arm order. The two question-only prompts are byte-identical within each pair. A question-only prediction may be reused across arms, with the two resulting scores reported explicitly, or resampled under a declared stability check. Reusing one prediction means it can match at most one of the two opposite gold verdicts. Either way, the evidence condition is assessed by correct verdicts on both arms, the direction of the verdict transition, and strict correctness on both arms. Report each pair and its source family alongside aggregate counts. Keep condition names and `manifest.json` outside model prompts.

## Interpretation and verification

These are post-validation diagnostics from reused public releases. They do not extend the main validation set or provide independent confirmation of its model rankings. Four substitutions are missing-evidence contrasts and only one demonstrates incompatible coverage, so report transition types separately. Evidence substitutions naturally change text length and source vocabulary even when stable IDs and slot counts remove order and cardinality differences. A model may recall public values; the packet-only grading target still requires support from the excerpts. Twelve wording comparisons and five evidence pairs are too few for reliable product-level inference. Report paired counts by item and family and reserve any replication or confirmatory inference for newly held-out source products.

`manifest.json` records the parent and diagnostic data hashes, the pair mapping, the exact changed slots, and the original source for each substitution. `wording_witnesses.jsonl` and `pair_witnesses.jsonl` contain executable references for every calculable neutral item and every original matched packet. The substitution arm has no calculable target under its new evidence. The validator checks the parent hashes, dataset and matching invariants, both local scoring controls, identical matched question-only prompts, and all numeric witnesses. Run it from the repository root.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 comparison_bench/data/diagnostic_v2/verify.py
```

Version 2.0.0-diagnostic was checked offline. No model runs are included.
