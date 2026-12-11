# llm-inference-bench

[![tests](https://github.com/KernerlRace/llm-inference-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/KernerlRace/llm-inference-bench/actions/workflows/tests.yml)

How fast, how good and how cheap is a local LLM on an 8 GB consumer GPU? This benchmark runs Qwen2.5 1.5B, 3B and
7B at three quantizations (Q4_K_M, Q8_0, F16) on an RTX 3060 Ti. It measures latency, throughput, VRAM and power,
checks the quality cost of each quantization, and turns it all into a price per million tokens next to AWS.

*Developed in a private repository and moved to this account in November 2026, so the commit history here starts then.*

**Results** (RTX 3060 Ti 8 GB, Windows 11, 2026-11-21):

* **Size beats precision.** Q8_0 costs nothing measurable (+0.05–0.2% perplexity) and Q4_K_M about 5%. A
  model twice as large at Q4 beats a smaller one at F16 on quality, VRAM and speed alike.
* **Decode is memory-bound:** 211 tok/s for 1.5B, 137 for 3B and 73 for 7B (all Q4_K_M). 7B reads its weights at
  340 GB/s, 76% of the card's 448 GB/s; small models fall short of
  that as fixed per-token work weighs more. Spilling past VRAM is costly: 15% of 3B F16 on the CPU cost 42% of its
  speed, and 31% of 7B Q8_0 cost two-thirds.
* **`--kv-unified` doubles throughput at 2–4 streams.** By default llama-server, and Ollama, which runs it, keep one
  KV buffer per slot, and decoding slows 3× when the busy slots are not adjacent. The slowdown was found in the
  server's own logs and the fix confirmed with an A/B run.
* **Local is cheap only when busy.** 7B Q4 on llama-server costs £0.025 of electricity per million tokens at 8
  streams but £0.15 at one, more than Bedrock's list price for Ministral 8B. A g5.xlarge at this throughput costs 4–5× Bedrock.

![speed vs quality](results/charts/quality_vs_speed.png)

## Setup

| | |
|---|---|
| GPU | NVIDIA RTX 3060 Ti, 8 GB GDDR6, 448 GB/s, 220 W limit, driver 621.14 |
| OS | Windows 11 Pro 26300 |
| Backend 1 | Ollama 0.40.16, `OLLAMA_NUM_PARALLEL=8`, `OLLAMA_CONTEXT_LENGTH=2048` per slot, flash attention on ([scripts/serve_ollama.ps1](scripts/serve_ollama.ps1)) |
| Backend 2 | llama.cpp `llama-server` b12572 (CUDA 13.5 build) on **the same GGUF files** Ollama serves, 8 slots × 2048 tokens, `-fa on` |
| Models | Qwen2.5-Instruct 1.5B / 3B / 7B from the Ollama library, tags `qwen2.5:{size}-instruct-{q4_K_M,q8_0,fp16}` |
| Harness | Python 3.12+, `httpx` against the OpenAI-compatible `/v1/chat/completions`, NVML for memory and power |

The harness only talks to an OpenAI-compatible URL. The same command runs against the planned inference server
(or vLLM, or anything else) with `--base-url http://server:8000/v1 --backend openai`.

## Method

**Speed**, per model, after a warm-up batch at the highest concurrency (it brings the GPU clocks up and opens
the connections):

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

## Results

All numbers come from one run on 2026-11-21 (`results/runs/`, harness commit `c7dca49`), rebuilt by `bench report`
into [results/summary.md](results/summary.md), which has every table for both backends.

### Quality: what each quantization costs

| Model | MMLU (285 q, 95% CI) | Δ vs F16 | Perplexity, WikiText-2 | Δ vs F16 | Weights, GB |
|---|---|---|---|---|---|
| 1.5B Q4_K_M | 61.8% (56.0–67.2) | −4.9 pp | 10.20 ± 0.21 | **+5.4%** | 0.99 |
| 1.5B Q8_0 | 66.0% (60.3–71.2) | −0.7 pp | 9.69 ± 0.20 | +0.05% | 1.6 |
| 1.5B F16 | 66.7% (61.0–71.9) | – | 9.68 ± 0.20 | – | 3.1 |
| 3B Q4_K_M | 67.0% (61.4–72.2) | −3.2 pp | 9.05 ± 0.19 | **+5.4%** | 1.9 |
| 3B Q8_0 | 70.9% (65.4–75.8) | +0.7 pp | 8.60 ± 0.18 | +0.20% | 3.3 |
| 3B F16 | 70.2% (64.6–75.2) | – | 8.59 ± 0.18 | – | 6.2 |
| 7B Q4_K_M | 75.8% (70.5–80.4) | +1.4 pp vs Q8 | 7.40 ± 0.15 | +2.1% vs Q8 | 4.7 |
| 7B Q8_0 | 74.4% (69.0–79.1) | – | 7.25 ± 0.15 | – | 8.1 |

* **Q8_0 is free.** Perplexity moves by 0.05–0.2%, well inside its own error bar. MMLU moves by less than one
  question in a hundred, in both directions.
* **Q4_K_M costs about 5% perplexity** at 1.5B and at 3B, and 2% against Q8 at 7B. On MMLU it loses 3–5 points at
  1.5B and 3B. But 285 questions give a ±5.5-point interval, so MMLU alone cannot tell Q4 from F16; at 7B, Q4 even
  scores higher. Perplexity can tell them apart, which is why both are measured.
* **A bigger model at Q4 beats a smaller one at F16.** 3B Q4_K_M has lower perplexity than 1.5B F16 (9.05 vs 9.68).
  It also needs less VRAM (2.7 vs 3.6 GiB) and decodes faster (137 vs 100 tok/s). 7B Q4_K_M beats 3B F16 the same
  way. On an 8 GB card, spend memory on parameters, not on bits.

![quality drop](results/charts/quality_drop.png)

### Speed: single stream on Ollama

The prompt is ~1,040 tokens, the answer 256 tokens, and each model ran 5 repeats. "In VRAM" is the share of the
model that Ollama placed on the GPU.

| Model | In VRAM | TTFT, s | Prefill, tok/s | Decode, tok/s | VRAM for the model, GiB |
|---|---|---|---|---|---|
| 1.5B Q4_K_M | 100% | 0.146 ± 0.006 | 7,105 | 211.0 ± 3.5 | 1.63 |
| 1.5B Q8_0 | 100% | 0.134 ± 0.004 | 7,742 | 170.6 ± 0.9 | 2.25 |
| 1.5B F16 | 100% | 2.891 ± 0.294 | 362 | 100.5 ± 1.6 | 3.62 |
| 3B Q4_K_M | 100% | 0.243 ± 0.005 | 4,283 | 137.3 ± 1.3 | 2.67 |
| 3B Q8_0 | 100% | 0.233 ± 0.003 | 4,464 | 98.5 ± 0.2 | 3.93 |
| 3B F16 | **85%** | 0.373 ± 0.020 | 2,794 | 33.7 ± 0.1 | 6.11 |
| 7B Q4_K_M | 100% | 0.470 ± 0.013 | 2,215 | 72.7 ± 0.6 | 5.24 |
| 7B Q8_0 | **69%** | 1.010 ± 0.042 | 1,031 | 11.9 ± 0.1 | 6.12 |

Decode speed is limited by memory bandwidth, because every token reads every weight once:

* 7B Q4_K_M reads 4.7 GB × 72.7 tok/s = 340 GB/s, 76% of the card's 448 GB/s.
* 3B Q8_0 reaches 72% of it, and 1.5B F16 reaches 69%.

Small models reach less: 1.5B Q4_K_M reads only 46%, because the fixed work per token (sampling, kernel launches,
HTTP) weighs more. Still, halving the bits nearly doubles the speed, up to the point where a model no longer fits in VRAM and layers move
to the CPU. 3B F16 then drops to a third of 3B Q8_0's speed.

![decode](results/charts/decode.png)

### Ollama against llama-server on the same files

Ollama 0.40 runs llama.cpp's own `llama-server` underneath, so on the same GGUF file the two should match. For most
models they do, with decode within 4%. Three cells differ, and in each case the difference comes from the settings
Ollama chooses, not from the engine:

| Model | Ollama | llama-server | Why |
|---|---|---|---|
| 3B F16, decode | 33.7 tok/s (85% in VRAM) | **58.4 tok/s** (all layers) | Ollama reserves KV and compute memory for 8 slots before it places the layers, decides 15% of the model does not fit, and runs that part on the CPU. llama-server with `-ngl 99` fits the whole model in 6.55 GiB. |
| 7B Q8_0, decode | 11.9 tok/s (69% in VRAM) | 35.6 tok/s | Ollama estimates the same way. llama-server keeps every layer on the GPU, but 7.05 GiB plus the desktop's 1.5 GiB is more than 8 GiB, and its prefill falls to 464 tok/s (7B Q4: 2,334). That points to the Windows driver moving VRAM into system RAM. This is inferred, not measured directly. |
| 1.5B F16, TTFT | 2.89 s (362 tok/s prefill) | **0.14 s** (7,252 tok/s) | Ollama starts llama-server with `-b 1024 -ub 1024` and mmap off; plain llama-server uses its defaults. I did not isolate which of these settings causes the 20× gap. |

### Concurrency, and a 2× fix found on the way

With 8 streams every model that fits in VRAM gets 3–6× its single-stream throughput (1.5B Q8_0: 650 tok/s; 7B Q4_K_M on
llama-server: 435). At 2 and 4 streams the main run was erratic on both backends. Repeats of the same batch
differed by up to ±190 tok/s and were sometimes slower than one stream:

![concurrency](results/charts/concurrency.png)

The cause was not the GPU: clock speed stayed at 1935 MHz while utilisation sank to 55%. Nor was it the harness:
llama-server's own log showed the same slow tokens. [llm_bench/slots.py](llm_bench/slots.py) groups those logs into
batches by which KV slots the requests landed in:

| Streams | Slots | Batches | Median ms per token |
|---|---|---|---|
| 2 | adjacent | 11 | 8.3 |
| 2 | gapped (e.g. 0 and 7) | 4 | 19.3 |
| 4 | adjacent | 5 | 9.6 |
| 4 | gapped | 18 | 30.7 |

All 8 models, llama-server; Ollama's log shows the same split (11.2 vs 38.5 ms at 4 streams).

With `-np 8` llama-server keeps one KV buffer per slot. When the active slots are not adjacent, each decode step
is about 3× slower. With 8 streams every slot is busy, so there are no gaps, and that is why c=8 was always stable.
`--kv-unified` (`-kvu`) puts all slots in one shared buffer. A/B run, interleaved, 12 batches per point
([results/kv_unified](results/kv_unified)):

| Model | Streams | One buffer per slot (default) | `-kvu` | Change |
|---|---|---|---|---|
| 1.5B Q4_K_M | 1 | 215 ± 4 | 213 ± 4 | 0.99× |
| 1.5B Q4_K_M | 2 | 207 ± 130 | 366 ± 23 | 1.77× |
| 1.5B Q4_K_M | 4 | 239 ± 142 | 492 ± 18 | **2.06×** |
| 1.5B Q4_K_M | 8 | 592 ± 62 | 621 ± 8 | 1.05× |
| 3B Q4_K_M | 1 | 137 ± 3 | 133 ± 2 | 0.98× |
| 3B Q4_K_M | 2 | 176 ± 79 | 236 ± 3 | 1.34× |
| 3B Q4_K_M | 4 | 174 ± 103 | 400 ± 3 | **2.30×** |
| 3B Q4_K_M | 8 | 606 ± 7 | 623 ± 5 | 1.03× |

![kv unified](results/kv_unified/throughput.png)

With `-kvu` a gapped batch of 4 takes 8.9 ms per token instead of 27.0: slot layout stops mattering, and throughput
rises with every added stream. A single stream is unaffected. Ollama 0.40 launches llama-server with `-np` set and
without `-kvu`, according to its own log. An Ollama service with 2–4 concurrent users therefore runs
into this effect. The main tables above are from the default settings, since that is what an unmodified install gets.

### Cost per million output tokens

These figures are in GBP, with electricity at the Ofgem cap (26.32p/kWh). They cover the models that fit in VRAM
and come from the llama-server run. "Busy" means 8 concurrent streams.

| Model | One user, GPU only | One user, whole PC* | Busy, GPU only | g5.xlarge at our tok/s, busy | Bedrock list, closest |
|---|---|---|---|---|---|
| 1.5B Q4_K_M | £0.055 | £0.075 | £0.022 | £0.43 | – |
| 3B Q4_K_M | £0.082 | £0.115 | £0.018 | £0.35 | Ministral 3B: £0.076 |
| 7B Q4_K_M | £0.151 | £0.213 | £0.025 | £0.49 | Ministral 8B: £0.114 |

\* GPU energy measured, plus an assumed 60 W for the rest of the PC.

* **One user is the expensive case.** A single stream leaves most of the GPU's memory bandwidth idle while the card
  still draws ~150 W. At one user, the electricity for 7B Q4 alone (£0.15–0.21) costs more than Bedrock charges for
  Ministral 8B (£0.11). With 8 streams, the same model costs £0.025.
* **A rented A10G only wins when it is busy.** At this card's throughput, a g5.xlarge costs £0.35–0.49 per million
  tokens with 8 streams, 4–5× the Bedrock list price. To match the cheapest Bedrock model, it would have to produce
  ~2,800 tok/s around the clock.
* These numbers leave out the hardware itself: a used 3060 Ti costs a few hundred pounds and has no hourly price.

![cost](results/charts/cost.png)

### Recommendations for my two services

* **Vision agent (local, one user, latency matters):** run 7B Q4_K_M on this card.
  * It is the best model that fits entirely in VRAM: 5.2 GiB, 76% on MMLU.
  * It answers a 1k-token prompt in under half a second and writes 73 tok/s.
  * Q8_0 7B does not fit and gains nothing measurable.
  * Caveat: the agent runs qwen2.5vl:7b, a vision model. Its image tokens add prefill time that this text
    benchmark does not cover.
* **RAG service (several users, long prompts, answer quality matters):** 7B Q4_K_M on llama-server with `-kvu`.
  * Measured at 8 streams, it produces 435 tok/s in total.
  * `-kvu` keeps 2–4 streams at their fair share instead of a third of it.
  * Its KV cache costs 56 KiB per token (28 layers × 4 KV heads × 128 × K and V × 2 bytes). That makes 4 slots
    × 4,096 tokens 0.9 GiB, the same budget as the 8 × 2,048 measured here.
  * Prefill runs at ~2,200 tok/s, so a 4k-token RAG prompt waits about 2 s for its first token. This is an
    estimate from the measured rate. Prompt length, not decode, will set this service's latency.
  * If that is too slow, 3B Q8_0 prefills twice as fast. It costs 5 MMLU points and 16% perplexity against 7B Q4.

## What went wrong

* **The first numbers were wrong by 3×.** The first smoke run reported a 0.40 s TTFT and 2,600 tok/s prefill for
  1.5B Q4. Three harness bugs caused it, all fixed before the real run ([results/smoke](results/smoke) has both
  runs):
  * `localhost` on Windows tries IPv6 first, so every new connection waited ~2 s.
  * A single warm-up request left the GPU clocks and the HTTP connections cold for the first batch.
  * The MMLU instruction sat in the user turn, so the 1.5B model started reasoning on 28 of 285 questions and its
    4-token answer was cut off.

  After the fixes: 0.14 s TTFT, 7,500 tok/s prefill and 0 unparsed answers.
* **The default Ollama serves one request at a time.** Ollama started from the tray queues concurrent requests, so
  the first concurrency sweep was flat. The benchmark sets `OLLAMA_NUM_PARALLEL=8`
  ([scripts/serve_ollama.ps1](scripts/serve_ollama.ps1)).
* **Windows Update ended the first overnight run.** At 22:55 it shut the PC down in the middle of a download.
  Nothing was lost except time, and `bench run --resume` now skips every model that already has a good result.
* **A 200 MB download dropped twice** (llama.cpp's CUDA build). The fix was `curl -C - --retry` and checking the zip
  before unpacking it.
* **Two to four users were slower than one.** This was not noise, as described above, and finding it took three
  wrong guesses: download traffic on the CPU, GPU clocks, and the harness. The GPU clock and utilisation columns
  went into the monitor so that the next guess could be checked against numbers.

## Limits

* **One machine.** Everything ran on one GPU with one driver, so absolute numbers will differ on other cards. The
  method and the ratios (Q8 ≈ F16, Q4 ≈ +5% perplexity, bandwidth-bound decode) should carry over.
* **Power.** Only the GPU board is measured. The rest of the PC is an assumed 60 W.
* **Cloud prices.**
  * The g5.xlarge numbers are estimates from this card's throughput, scaled by memory bandwidth. No A10G was run.
  * EC2 prices come from aggregators, because AWS renders its price table in JavaScript.
  * The Bedrock price for Llama 3.1 8B also comes from aggregators.
* **MMLU** is a 285-question subset with a ±5.5-point interval. It separates 1.5B from 7B, but not Q8 from F16.
* **Perplexity** is on 64 × 512 tokens of WikiText-2. That is enough to rank quantizations (error bars ±2%), but not
  to compare with published full-test-set numbers. KL divergence against the F16 logits would be more sensitive and
  is not measured.
* **VRAM budget.** Windows keeps ~1.5 GB of VRAM for the desktop, so 6.5 GB is the real budget here. A headless
  Linux server gets all 8 GB.
* **Prompt lengths.** Prompts are short in the concurrency sweep and ~1k tokens in the single-stream test. RAG
  prompts of 4–8k tokens would shift the balance toward prefill and KV memory.

## Data

* MMLU: Hendrycks et al., [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), MIT licence. The 285-item subset
  is in `data/mmlu_subset.jsonl`.
* WikiText-2 raw test set: Merity et al., [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext),
  CC BY-SA 3.0. Stored in `data/wikitext2_test.txt`.
* Qwen2.5-Instruct weights: Apache 2.0 for 1.5B and 7B, the Qwen Research licence for 3B. Pulled from the Ollama
  library.


## Reproduce

```bash
uv sync
uv run --group data python scripts/prepare_data.py   # only if data/ is missing; the subsets are tracked
powershell -File scripts/serve_ollama.ps1             # quit the Ollama tray app first
uv run bench check                                    # GPU, endpoint, which grid models are present
uv run bench run --pull                               # whole grid: speed, MMLU, perplexity; 30 min on a 3060 Ti
uv run bench run --backend llamacpp --phases speed    # the same grid on llama-server; 15 min
uv run bench report                                   # results/summary.md and results/charts/*.png
```

A run cut short continues with `--resume`. Extra llama-server flags pass through `--llama-arg`; the KV A/B is
`uv run bench --config configs/kv_unified.toml --results results/kv_unified/unified run --backend llamacpp
--phases speed --llama-arg=-kvu`, compared with `uv run python -m llm_bench.experiment results/kv_unified per_slot unified`.

Part of the grid: `uv run bench run --only 3b-instruct-q4 --phases speed`. Another machine:
`uv run bench run --backend openai --base-url http://host:8000/v1 --phases speed,mmlu`.

Tests run without a GPU or a model server: the harness is tested against an in-process fake OpenAI server that
streams tokens with known delays, so TTFT, decode speed and aggregate throughput have known right answers.

```bash
uv run ruff check . && uv run pytest -q
```
