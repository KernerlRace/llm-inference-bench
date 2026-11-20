# Smoke runs, kept as evidence

Both runs use Qwen2.5 1.5B Q4_K_M on the Ollama tray app with default settings (one request slot, so
concurrency queues), `configs/smoke.toml`, and Ollama downloads running in the background. They are not
benchmark results. They show what three harness bugs did to the numbers:

| | 1: before | 2: after |
|---|---|---|
| TTFT, ~1k-token prompt | 0.40 s | 0.14 s |
| Prefill | 2,600 tok/s | 7,500 tok/s |
| Throughput, 1 stream | 95 tok/s | 182 tok/s |
| MMLU (unparsed replies) | 0.589 (28) | 0.625 (0) |

1. `localhost` on Windows resolves to IPv6 `::1` first. Ollama listens on IPv4 only, so every new connection
   waited ~2 s for the fallback (400 ms for a batch of 8). Fixed with `127.0.0.1` in the config.
2. The warm-up was one short request: the GPU was still at idle clocks and the concurrency sweep still opened
   new connections. The warm-up is now one batch at the highest concurrency.
3. The MMLU instruction was only in the user turn. The model started reasoning on 10% of questions and the
   4-token reply was cut off before the letter. It now goes in the system message.
