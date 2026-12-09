# lumen

An LLM inference engine in modern C++20, with a CPU backend and a CUDA backend.

lumen runs Llama-architecture models (starting with the TinyStories checkpoints in llama2.c format).
It is built in small daily parts, each with tests; see [docs/ROADMAP.md](docs/ROADMAP.md) for the plan and
[docs/DEVLOG.md](docs/DEVLOG.md) for what each day added and why.

> **Status:** day 7 of the roadmap: it loads llama2.c checkpoints and generates text on the CPU or on an
> NVIDIA GPU (CUDA). On a Tesla T4, stories15M runs at about 1450 tok/s (64 steps) and 1700 tok/s
> (256 steps), greedy, with the same text as the CPU. Full benchmarks are day 8.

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
the prompt (as in llama2.c), `--threads` the CPU thread count. `./build/lumen -h` lists all options.

In a CUDA build, `--backend cuda` runs the model on the GPU:

```sh
./build-cuda/lumen -m stories15M.bin -z tokenizer.bin -i "Once upon a time" -n 64 -t 0 --backend cuda
```

### Benchmark

`lumen-bench` times greedy generation and every kernel of the forward pass at the model's shapes:

```sh
./build-cuda/lumen-bench -m stories15M.bin -z tokenizer.bin --backend cuda -n 64,256
```

## Layout

```
include/lumen/   public headers
src/             implementation
apps/            the lumen command-line program and lumen-bench
tests/           GoogleTest unit tests
docs/            roadmap and devlog
```

## License

MIT. Built with help from Claude Code; every part is reviewed and tested before it lands.

## Acknowledgements

lumen is a from-scratch C++20/CUDA reimplementation of the model, tokenizer and sampler described by
Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) (MIT). It reads the same checkpoint and
tokenizer formats, uses the same TinyStories models, and is checked against llama2.c's output, which
must match exactly for greedy and seeded generation. The C++ design, the CUDA backend, the tests and the
benchmarks are lumen's own.
