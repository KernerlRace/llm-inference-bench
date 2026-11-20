# llm-inference-bench

[![tests](https://github.com/KernerlRace/llm-inference-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/KernerlRace/llm-inference-bench/actions/workflows/tests.yml)

How fast, how good and how cheap is a local LLM on an 8 GB consumer GPU? This benchmark runs Qwen2.5 1.5B, 3B and
7B at three quantizations (Q4_K_M, Q8_0, F16) on an RTX 3060 Ti. It measures latency, throughput, VRAM and power,
checks the quality cost of each quantization, and turns it all into a price per million tokens next to AWS.

<!-- RESULTS:HEADLINE -->

## Setup

| | |
|---|---|
| GPU | NVIDIA RTX 3060 Ti, 8 GB GDDR6, 448 GB/s, 220 W limit, driver 621.14 |
| OS | Windows 11 Pro 26200 |
| Backend 1 | Ollama 0.40.16, `OLLAMA_NUM_PARALLEL=8`, `OLLAMA_CONTEXT_LENGTH=2048` per slot, flash attention on ([scripts/serve_ollama.ps1](scripts/serve_ollama.ps1)) |
| Backend 2 | llama.cpp `llama-server` b12572 (CUDA 13.5 build) on **the same GGUF files** Ollama serves, 8 slots × 2048 tokens, `-fa on` |
| Models | Qwen2.5-Instruct 1.5B / 3B / 7B from the Ollama library, tags `qwen2.5:{size}-instruct-{q4_K_M,q8_0,fp16}` |
| Harness | Python 3.12+, `httpx` against the OpenAI-compatible `/v1/chat/completions`, NVML for memory and power |

The harness only talks to an OpenAI-compatible URL. The same command runs against the planned inference server
(or vLLM, or anything else) with `--base-url http://server:8000/v1 --backend openai`.

## Method

**Speed**, per model, after one warm-up request:

* *Single stream*, 5 repeats: a fixed ~1.1k-token prompt (an excerpt of WikiText-2) asking for a long summary,
  up to 256 output tokens, greedy decoding.
  * **TTFT**: send to the first content token, measured on the client.
  * **Prefill tok/s**: prompt tokens / TTFT. A lower bound, since TTFT also contains one decode step and HTTP.
  * **Decode tok/s**: (output tokens − 1) / (time of last token − time of first token).
* *Concurrency sweep*: 1, 2, 4 and 8 simultaneous streams of short prompts (16 different topics), 3 repeats
  each. **Throughput** = all output tokens of the batch / wall time of the batch.
* Every request starts with a unique nonce in the system message. Ollama and llama.cpp reuse the KV cache of a
  matching prefix; without the nonce, repeats 2–5 would measure the cache instead of prefill.
* **VRAM**: NVML samples used memory every 100 ms. The table reports the peak minus the memory used before the
  model was loaded (the Windows desktop holds ~1.5 GB). Ollama's `/api/ps` reports how many of the model's
  bytes are in VRAM. Below 100%, layers run on the CPU, and the report marks that cell.
* **Power and energy**: the board's own energy counter (`nvmlDeviceGetTotalEnergyConsumption`, millijoules),
  read at the start and end of every request or batch, gives joules per output token. GPU board only.

**Quality**, so that speed is never reported alone:

* **MMLU**: a fixed stratified subset, 5 questions from each of the 57 subjects (285 items, seed 0,
  [scripts/prepare_data.py](scripts/prepare_data.py)). Zero-shot, through the same endpoint as the speed runs,
  greedy, the first standalone A–D in the reply counts. Accuracy with a 95% Wilson interval.
* **Perplexity**: `llama-perplexity` on the exact GGUF blob Ollama serves, over the first 64 × 512-token chunks of
  the WikiText-2 raw test set. Ollama's API does not return log-probabilities of prompt tokens, so this one step
  uses llama.cpp directly.
* Each quantization is compared with F16 of the same size. Perplexity is the more sensitive of the two: 285
  questions give an interval of about ±5.5 points, wider than the gap between quantizations.

**Cost** per 1M output tokens ([llm_bench/cost.py](llm_bench/cost.py), prices in [data/prices.toml](data/prices.toml),
all looked up on 2026-11-20):

* **Local**: measured joules per token × 26.32p/kWh, the
  [Ofgem price cap](https://www.ofgem.gov.uk/your-energy-supply/your-energy-bill/energy-price-cap-unit-rates-and-standing-charges)
  for 1 Oct – 31 Dec 2026, GB average, Direct Debit. "Whole PC" adds an **assumed** 60 W for the rest of the
  machine; that 60 W is not measured.
* **AWS g5.xlarge** (1× A10G 24 GB): $1.006/h on demand in us-east-1 ($1.277/h in London). The throughput is the
  one measured here, since no A10G was available. The scaled estimate multiplies it by 600/448, the ratio of
  memory bandwidths, because decode reads every weight once per token. It assumes the instance is busy every
  hour you pay for.
* **Amazon Bedrock** on-demand list price for the closest small model it sells (Qwen2.5 is not on Bedrock):
  Ministral 3B 3.0 at $0.10 and Ministral 8B 3.0 at $0.15 per 1M output tokens (both from the
  [Bedrock pricing page](https://aws.amazon.com/bedrock/pricing/), US East). Llama 3.1 8B Instruct is listed at
  $0.22 by price aggregators. USD→GBP at 1.32.

Every run is saved as JSON in [results/runs](results/runs). Each file holds every request's raw timings, the
GPU window, the environment (GPU, driver, Ollama version, server settings, harness commit) and the summaries.
`bench report` rebuilds every table and chart from those files.

<!-- RESULTS:BODY -->

## Reproduce

```bash
uv sync
uv run --group data python scripts/prepare_data.py   # only if data/ is missing; the subsets are tracked
powershell -File scripts/serve_ollama.ps1             # quit the Ollama tray app first
uv run bench check                                    # GPU, endpoint, which grid models are present
uv run bench run --pull                               # whole grid: speed, MMLU, perplexity; ~2 h on a 3060 Ti
uv run bench run --backend llamacpp --phases speed    # the same grid on llama-server
uv run bench report                                   # results/summary.md and results/charts/*.png
```

Part of the grid: `uv run bench run --only 3b-instruct-q4 --phases speed`. Another machine:
`uv run bench run --backend openai --base-url http://host:8000/v1 --phases speed,mmlu`.

Tests run without a GPU or a model server: the harness is tested against an in-process fake OpenAI server that
streams tokens with known delays, so TTFT, decode speed and aggregate throughput have known right answers.

```bash
uv run ruff check . && uv run pytest -q
```
