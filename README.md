# Statistical Comparability Benchmark

When two figures are correctly quoted, does the available evidence justify the proposed statistical comparison? This pilot tests the decision, supporting source passages, and a methodologically valid repair. Some tasks also ask for an exact or appropriately rounded numerical result.

The developed pilot has **24 tasks in 16 source families**. Its evidence consists of short, attributed paraphrases of official releases. The benchmark is intentionally small. See the [research and budget protocol](comparison_bench/PROTOCOL.md), [related work and sources](comparison_bench/RELATED_WORK.md), and [data documentation](comparison_bench/data/README.md).

## Reproduce without a model

From the repository root, use Python 3.9 or later. Evaluation and validation use the standard library.

~~~sh
python3 -m unittest discover -s tests -v
python3 -m comparison_bench validate --distractors \
  comparison_bench/data/distractors_a.jsonl comparison_bench/data/distractors_b_c.jsonl

python3 -m comparison_bench run --backend reference --batch-size 24 \
  --distractors comparison_bench/data/distractors_a.jsonl comparison_bench/data/distractors_b_c.jsonl \
  --output runs/reference

python3 -m comparison_bench run --backend cite-all --batch-size 24 \
  --distractors comparison_bench/data/distractors_a.jsonl comparison_bench/data/distractors_b_c.jsonl \
  --output runs/cite-all
~~~

The reference run checks the scoring contract. The cite-all control uses the correct verdict, repair and numeric result, then cites every passage. It tests the scoring protocol's evidence discrimination. To reproduce its clean-packet counterpart, omit --distractors and use a new output directory.

## Model evaluation

The local backend uses an OpenAI-compatible endpoint on loopback. Both macOS Metal and CUDA runtimes can provide this endpoint. For example, use [llama.cpp](https://github.com/ggml-org/llama.cpp) with an appropriate GGUF model.

~~~sh
llama-server -m /path/to/model.gguf --alias stats-model \
  --host 127.0.0.1 --port 18731 -ngl 99 -c 4096

python3 -m comparison_bench run --backend local --model stats-model \
  --seed 1212 --batch-size 4 --max-tokens 768 --max-calls 6 \
  --distractors comparison_bench/data/distractors_a.jsonl comparison_bench/data/distractors_b_c.jsonl \
  --output runs/local
~~~

A Mac runtime based on node-llama-cpp is also available. Use a standalone Node.js installation that supports native packages.

~~~sh
npm install --prefix .runtime/mac node-llama-cpp@3.22.4
node scripts/serve_mac.mjs .runtime/mac /path/to/model.gguf 18731
~~~

Pass the local model's reported ID in the CLI. The provided Mac server uses the GGUF basename, Metal, and a 4,096-token context. For split GGUF files, place all shards in the same directory and pass the first shard. The Mac pilot used Node.js 24.11.1 and [Qwen2.5‑7B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF). The verified shard SHA-256 values are listed below for reproducibility.

| Shard | SHA-256 |
|---|---|
| qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf | dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db |
| qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf | 539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a |

### Subscription evaluation

An existing Codex session signed in to ChatGPT can run the same benchmark. The adapter uses subscription authentication, runs in a detached temporary directory with read-only access, and disables web search. It records calls and any usage fields returned by the CLI. [Codex authentication](https://learn.chatgpt.com/docs/auth)

~~~sh
codex login status

python3 -m comparison_bench run --backend codex --model gpt-6-luna \
  --seed 1212 --batch-size 4 --max-calls 6 \
  --distractors comparison_bench/data/distractors_a.jsonl comparison_bench/data/distractors_b_c.jsonl \
  --output runs/luna-full

python3 -m comparison_bench run --backend codex --model gpt-6-luna \
  --seed 1212 --batch-size 4 --max-calls 6 --view question-only \
  --output runs/luna-question-only

python3 -m comparison_bench compare runs/luna-question-only runs/luna-full
python3 -m comparison_bench budget
~~~

The question-only condition tests whether a model can predict the full-packet verdict from the question and general knowledge. It measures verdict agreement alone. The compared runs use identical case order and batch size. The shared SQLite ledger reserves calls before execution and keeps failed attempts in the allowance. A CLI task may involve provider retries, and the subscription ledger counts client invocations and reported tokens. OpenAI API billing is separate. [OpenAI billing](https://help.openai.com/en/articles/9039756-managing-billing-for-chatgpt-and-the-api-platform)

## Reading results

- Each run writes its data hashes and settings to config.json, raw responses and case scores to call-*.json, and summary metrics to summary.json.
- Evaluated-case metrics exclude infrastructure errors. Planned-case rates count any uncompleted case as zero and are accompanied by attempted, evaluated, failed, and unattempted counts. Malformed answers and tool-policy violations remain model failures.
- The strict metric combines response format, verdict, repair, applicable numeric result, and evidence selection. Report verdict and numeric performance separately. A proposed value can appear in the question, so a correct number alone cannot establish grounded reasoning.
- Use the same batch size and case order when comparing models. Optional context passages are from real sources. Their displayed IDs and order are independent of the annotation roles.

## Frozen validation matrix

The formal pack has 120 cases. The 90 individually authored cases are the primary cohort. The 30 World Development Indicators cases are a templated transfer cohort and are resampled as one source cluster. Each full-evidence condition receives the same official snippets and measurement catalog. Program mode returns a bounded arithmetic expression whose cited inputs are checked before Decimal execution.

The [study design](paper/STUDY.md) and [freeze manifest](paper/FORMAL_FREEZE.json) document the prespecified comparisons. The [results](paper/RESULTS.md) give paired effects, denominators, and error analyses. The original core was frozen at commit `14e5ea0953f2bb4785886024cc36010d6211350e`. The commands below use a fresh local output directory and the released case data. To replay the exact code snapshot, run them from a checkout of that commit.

~~~sh
python3 -m comparison_bench validate --data comparison_bench/data/validation/*.jsonl
python3 -m comparison_bench.experiment freeze --output runs/formal \
  --development comparison_bench/data/anchored/*.jsonl
python3 -m comparison_bench.experiment run --output runs/formal \
  --conditions luna-direct terra-direct sol-direct luna-program sol-program luna-question-only
python3 -m comparison_bench.study runs/formal/luna-direct runs/formal/sol-direct \
  --metric strict --subset authored
~~~

For any new model invocation on batched tasks, pass `--opaque-case-ids` to the individual `comparison_bench run` command to display position keys while keeping the original IDs in local results. The original formal matrix used descriptive response keys. The masked follow-up used the same six selected batches at size six, with fixed cases, evidence, aliases, and model settings. Use either key style consistently across model conditions.

~~~sh
python3 scripts/verify_numeric_witnesses.py --require-complete
python3 scripts/audit_validation_shortcuts.py
python3 -m unittest discover -s tests -p 'test_comparison*.py'
~~~

The original preparation included two additional development files whose fingerprints are preserved in the archived manifest. The public commands freeze a new replay using the released pilot and validation files. The manifest checks corpus and code fingerprints before running. A resumed run retains previous transport attempts and leaves scored responses intact. The WDI generator uses archived Indicators API responses. The released validation JSONL contains the exact evidence values used for evaluation.

For a new masked direct run on the entire frozen dataset, use the same case order seed, batch size, and reasoning setting across models. The example below uses Luna. Substitute the provider's Sol or Terra identifier and set a different output directory for the matched arms. For evidence projection, add `--view question-only` and score verdict agreement.

~~~sh
python3 -m comparison_bench run --data comparison_bench/data/validation/*.jsonl \
  --backend codex --model gpt-6-luna --numeric-mode direct --opaque-case-ids \
  --seed 20261213 --batch-size 6 --max-calls 20 --effort low --timeout 270 \
  --output runs/masked-luna-direct
~~~

## External evaluation handoff

`scripts/publish_evaluation_spec.py` exports model-visible full-evidence direct prompts and a checksummed manifest to a project-external exchange directory. The publisher validates the released case fingerprints and compares each generated prompt with the corresponding legacy prompt after substituting position keys. The private scoring map stays in the study run directory.

`scripts/dispatch_claude_round.py` writes a new authorized round file and prints the exact message to send to the existing Claude experiment session. Every command names its model and batch IDs. The importer verifies authorized coverage, request and response fingerprints, raw provider records, and prior attempts. It writes frozen scores under the study run directory and preserves tool, interface, and response-format deviations in the report. [Desktop subagent protocol and reporting](paper/STUDY.md#cross-vendor-evaluation)

~~~sh
python3 scripts/publish_evaluation_spec.py runs/comparison-formal-120 /path/to/exchange
python3 scripts/import_claude_delivery.py /path/to/exchange MODEL_ID RUN_ID \
  --command-id COMMAND_ID --match-run runs/comparison-formal-120/opaque-sol-61
python3 scripts/report_cross_vendor.py
~~~

The [V2 question and evidence pilot](comparison_bench/data/diagnostic_v2/) keeps diagnostic revisions separate from the 120-case V1 freeze. The [12-case neutral holdout](comparison_bench/data/neutral_holdout/) has its own fingerprint, prompt hashes, and analysis plan.

## V3 frozen inputs and offline replay

The V3 direct suite contains 90 neutral rewrites and 310 new cases across six cohorts. Its 400 cases exclude the V1 WDI transfer suite. The [frozen input index](comparison_bench/data/neutral_v3/frozen_specs/index.json) pins the original study and exchange manifests. A checkout can verify all 67 direct prompts and both verdict-only prompts for each batch without model access.

~~~sh
python3 -B scripts/verify_v3_frozen_inputs.py

EXCHANGE_DIR=/path/to/exchange
python3 -B scripts/verify_v3_frozen_inputs.py \
  --restore-study-inputs "$PWD" --exchange "$EXCHANGE_DIR"
~~~

Restoration checks the exact bytes of existing files and creates missing inputs. Keep the private reference labels and batch mappings in the checkout. Evaluators receive the input-only files under the exchange directory's `spec/`.

Score replay also requires the authorized raw run archives. Place them in the study run and exchange directories with their original request and response files. The gateway root points to the V3 gateway archive. The coverage and pair reports both identify missing requests, transport errors, output truncation, and parse errors.

~~~sh
python3 -B scripts/report_v3_direct_coverage.py \
  --exchange "$EXCHANGE_DIR" --api-root runs/comparison-ai-galaxy-v3
python3 -B scripts/report_v3_direct_pairs.py \
  --exchange "$EXCHANGE_DIR" --api-root runs/comparison-ai-galaxy-v3
~~~

## December 2026 experiment archive

The archival snapshot includes the benchmark code, reference data, and frozen specifications. The release assets include reviewed experiment reports, hashed prompts, and selected model replies. The archive manifest identifies the origin and transformation of each item. Use the frozen input verification command above to reconstruct the benchmark inputs. Some strict replay commands also expect the full provider and runner archives.

The V3 direct report uses the 400 planned cases as its denominator and records coverage separately. At the archival cutoff, GLM had attempted 246 cases, produced 174 scorable responses, and had 18 attempted cases without a terminal record. The newer evidence intervention that holds all numeric inputs fixed was stopped during the Sol run. Its partial records are separate from results of the earlier intervention. Claude Desktop results use an exploratory protocol with different execution settings.

[Download the December 2026 archival release](https://github.com/EthanY666999/statistical-comparability-benchmark/releases/tag/archive-2026-12-13)

The Claude Desktop subagent records are exploratory because their wrapper and tool access differ. Replaying those records requires the original exchange path used in the recorded tool calls.
