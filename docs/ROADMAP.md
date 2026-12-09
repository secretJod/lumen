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
| 8 | Benchmarks | extend `lumen-bench`, CPU vs T4 numbers in the README | |
| 9+ | Extensions | int8 weight quantization, batched prompt processing, faster attention | |

## Design rules

- C++20, no external runtime dependencies (GoogleTest only for tests).
- Every resource is owned by an RAII type: files (`MappedFile`), backend memory (`Buffer`), threads (`std::jthread`).
- The forward pass is written once against `Backend`; CPU and CUDA only implement kernels.
- The CPU backend is the reference. Every CUDA kernel is tested against it.
