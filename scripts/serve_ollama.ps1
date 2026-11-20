# Starts Ollama with the settings the benchmark records in configs/grid.toml.
# Quit the Ollama tray app first (it runs its own server on the same port with default settings).
#
#   OLLAMA_NUM_PARALLEL=8     eight request slots, so concurrency 8 really runs in one batch instead of queueing
#   OLLAMA_CONTEXT_LENGTH=2048  per slot; KV cache is allocated for 8 x 2048 tokens. The ~1.1k-token speed prompt
#                               plus 256 output tokens fits, and a bigger context would push 3B F16 out of VRAM
#   OLLAMA_FLASH_ATTENTION=1  smaller attention buffers, the same choice llama-server gets with -fa on
#   OLLAMA_KEEP_ALIVE=60m     the harness unloads models itself

$env:OLLAMA_NUM_PARALLEL = "8"
$env:OLLAMA_CONTEXT_LENGTH = "2048"
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KEEP_ALIVE = "60m"
ollama serve
