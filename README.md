# lumen

An LLM inference engine in modern C++20, with a CPU backend and a CUDA backend.

lumen runs Llama-architecture models (starting with the TinyStories checkpoints in llama2.c format).
It is built in small daily parts, each with tests; see [docs/ROADMAP.md](docs/ROADMAP.md) for the plan and
[docs/DEVLOG.md](docs/DEVLOG.md) for what each day added and why.

> **Status:** v1.0. All ten roadmap days are done: llama2.c checkpoints run on the CPU or an NVIDIA GPU
> (CUDA), with int8 weights and batched prompt processing. Greedy text matches llama2.c exactly.
> Benchmarks and charts: **[secretjod.github.io/lumen](https://secretjod.github.io/lumen/)**.
> Try it in your browser: **[secretjod.github.io/lumen/demo](https://secretjod.github.io/lumen/demo/)**.

![lumen generating a story on the CPU (4 threads, real-time capture)](docs/assets/demo-terminal.gif)

The same code compiled to WebAssembly, running in a browser tab (single thread):

![lumen running in the browser](docs/assets/demo-browser.gif)

## Features

- C++20 core, no runtime dependencies; a CPU backend (thread pool) and a CUDA backend, both behind one
  `Backend` interface. The forward pass is written once.
- Llama architecture with grouped-query attention, RoPE, SwiGLU; llama2.c checkpoint and tokenizer formats.
- Greedy, temperature and top-p sampling; output identical to llama2.c for greedy generation.
- int8 weights (`--quant int8`): group-of-32 symmetric quantization at load time, 3.6x less weight memory.
- Batched prompt processing: the prompt runs as matrix-matrix products, 5-11x faster on a T4.
- Tests for every kernel on both backends against a double-precision reference, the full forward pass
  against an independent reference model, and real-model checks; ASan/UBSan in CI.

## Speed

Greedy generation, 256 steps, tokens per second (median). Kaggle: 4 vCPUs (Xeon @ 2.00GHz) and a Tesla T4.

| model | CPU 1 thread | CPU 4 threads | T4 float32 | T4 int8 |
|---|---|---|---|---|
| stories15M | 144 | 249 | 1973 | 2364 |
| stories42M | 48 | 106 | 1044 | 1703 |
| stories110M | 19 | 43 | 466 | 902 |

Prompt processing, batched vs one token at a time on the T4: 10.9x (15M, 256 tokens), 7.5x (42M, 512),
5.2x (110M, 512). More in [docs/DEVLOG.md](docs/DEVLOG.md) and the raw JSON in [docs/results](docs/results).

## Build and test

Needs CMake 3.24+ and a C++20 compiler (GCC 11+, Clang 16+, Apple Clang 15+).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

With sanitizers:

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DLUMEN_SANITIZE=ON
cmake --build build-asan -j && ctest --test-dir build-asan
```

### With CUDA

Needs the CUDA toolkit (nvcc, CUDA 11.8+ recommended). The backend is off by default:

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DLUMEN_CUDA=ON
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

`CMAKE_CUDA_ARCHITECTURES` defaults to 75 (Tesla T4); pass e.g. `-DCMAKE_CUDA_ARCHITECTURES=86` for an
RTX 30xx. In a CUDA build every kernel test runs on both backends, and extra tests check that CUDA
logits and greedy text match the CPU.

## Run

Download `stories15M.bin` and `tokenizer.bin` from [llama2.c](https://github.com/karpathy/llama2.c), then:

```sh
./build/lumen -m stories15M.bin -z tokenizer.bin -i "Once upon a time" -n 64 -t 0
```

`-t` is the temperature (0 = greedy), `-p` top-p, `-s` the seed, `-n` the number of steps including
the prompt (as in llama2.c), `--threads` the CPU thread count, `--quant int8` int8 weights, `--prefill token`
feeds the prompt one token at a time instead of in batches. `./build/lumen -h` lists all options.

In a CUDA build, `--backend cuda` runs the model on the GPU:

```sh
./build-cuda/lumen -m stories15M.bin -z tokenizer.bin -i "Once upon a time" -n 64 -t 0 --backend cuda
```

### Benchmark

`lumen-bench` times greedy generation (median of `--runs`), and optionally prompt processing, int8
accuracy and every kernel of the forward pass, and can write JSON:

```sh
./build-cuda/lumen-bench -m stories15M.bin -z tokenizer.bin --backend cuda --quant int8 -n 64,256 \
    --prefill 256 --accuracy 256 --kernels --json result.json
```

## Layout

```
include/lumen/   public headers
src/             implementation
apps/            the lumen command-line program and lumen-bench
tests/           GoogleTest unit tests
docs/            roadmap, devlog, results page (index.html) and benchmark JSON
```

## License

MIT. Built with help from Claude Code; every part is reviewed and tested before it lands.

## Acknowledgements

lumen is a from-scratch C++20/CUDA reimplementation of the model, tokenizer and sampler described by
Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) (MIT). It reads the same checkpoint and
tokenizer formats, uses the same TinyStories models, and is checked against llama2.c's output, which
must match exactly for greedy and seeded generation. The C++ design, the CUDA backend, the tests and the
benchmarks are lumen's own.
