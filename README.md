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

~~~sh
python3 -m comparison_bench validate --data comparison_bench/data/validation/*.jsonl
python3 -m comparison_bench.experiment freeze --output runs/formal \
  --development comparison_bench/data/anchored/*.jsonl
python3 -m comparison_bench.experiment run --output runs/formal \
  --conditions luna-direct terra-direct sol-direct luna-program sol-program luna-question-only
python3 -m comparison_bench.study runs/formal/luna-direct runs/formal/sol-direct \
  --metric strict --subset authored
~~~

Pass the additional development paths when reproducing a study that used those paths. The manifest checks corpus and code fingerprints before running. A resumed run retains previous transport attempts and leaves scored responses intact. To launch the local conditions, start the Mac server with 8,192 context tokens and use qwen-direct and qwen-program. The WDI generator takes unmodified Indicators API responses. The frozen JSONL contains the exact evidence values used for evaluation.
