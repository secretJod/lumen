# Roadmap

lumen is built one part per day. Each part lands with its tests and a [DEVLOG](DEVLOG.md) entry.

| Day | Part | What it adds | Status |
|---|---|---|---|
| 1 | Foundation | `Config`, `MappedFile` (mmap), `View`/`Buffer` + the `Backend` interface, `ThreadPool`, CMake, sanitizer build, CI | done |
| 2 | CPU kernels | `CpuBackend`: matmul, RMSNorm, RoPE, attention (with GQA), SwiGLU, add; `make_backend` | done |
| 3 | Model loading + forward pass | llama2.c checkpoint reader, `Transformer` with KV cache; test against an independent reference implementation | done |
| 4 | Tokenizer | SentencePiece-style BPE (`tokenizer.bin`), byte fallback, decode | done |
| 5 | Sampler + generation | greedy / temperature / top-p, `generate()`, the `lumen` CLI; greedy output checked token for token against llama2.c | done |
| 6 | CUDA backend | memory, RMSNorm, warp-per-row matmul, RoPE, attention (with GQA), SwiGLU, add; every kernel test runs on both backends; CUDA logits and greedy text match the CPU on a Kaggle T4 | done |
| 7 | CUDA performance | `lumen-bench`; one stream and pinned download; fused qkv, w1/w3/SwiGLU and add+RMSNorm (88 to 57 launches per token); attention split over positions; +9% (64 steps) and +19% (256 steps) on a T4 | done |
| 8 | Benchmarks | `lumen-bench` medians and JSON; stories15M/42M/110M on CPU (1/2/4 threads) and a T4; text identical to llama2.c; [results page](https://secretjod.github.io/lumen/) | done |
| 9 | int8 weights | group-of-32 symmetric int8, quantized at load time, `matmul_q8` on CPU and CUDA; 3.6x less weight memory, up to +94% on the T4 (110M) | done |
| 10 | Batched prompt | `forward_prompt`: matrix-matrix products and causal attention over the batch; 5-11x faster prompts on the T4, same greedy text | done |
| later | Not done | fused int8 dot product on the CPU (int8 is slower there today), tiled GEMM for prefill, attention that shares keys across a batch | |

## Design rules

- C++20, no external runtime dependencies (GoogleTest only for tests).
- Every resource is owned by an RAII type: files (`MappedFile`), backend memory (`Buffer`), threads (`std::jthread`).
- The forward pass is written once against `Backend`; CPU and CUDA only implement kernels.
- The CPU backend is the reference. Every CUDA kernel is tested against it.
