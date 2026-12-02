# lumen

An LLM inference engine in modern C++20, with a CPU backend and a CUDA backend.

lumen runs Llama-architecture models (starting with the TinyStories checkpoints in llama2.c format).
It is built in small daily parts, each with tests; see [docs/ROADMAP.md](docs/ROADMAP.md) for the plan and
[docs/DEVLOG.md](docs/DEVLOG.md) for what each day added and why.

> **Status:** day 3 of the roadmap: it loads llama2.c checkpoints and runs the full forward pass on the CPU.
> Text in / text out arrives with the tokenizer (day 4) and sampler (day 5).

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

## Layout

```
include/lumen/   public headers
src/             implementation
tests/           GoogleTest unit tests
docs/            roadmap and devlog
```

## License

MIT. Built with help from Claude Code; every part is reviewed and tested before it lands.
