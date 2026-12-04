# lumen

An LLM inference engine in modern C++20, with a CPU backend and a CUDA backend.

lumen runs Llama-architecture models (starting with the TinyStories checkpoints in llama2.c format).
It is built in small daily parts, each with tests; see [docs/ROADMAP.md](docs/ROADMAP.md) for the plan and
[docs/DEVLOG.md](docs/DEVLOG.md) for what each day added and why.

> **Status:** day 4 of the roadmap: it loads llama2.c checkpoints, runs the full forward pass on the CPU and tokenizes text.
> Text generation arrives with the sampler (day 5).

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

## Run

Download `stories15M.bin` and `tokenizer.bin` from [llama2.c](https://github.com/karpathy/llama2.c), then:

```sh
./build/lumen -m stories15M.bin -z tokenizer.bin -i "Once upon a time" -n 64 -t 0
```

`-t` is the temperature (0 = greedy), `-p` top-p, `-s` the seed, `-n` the number of steps including
the prompt (as in llama2.c), `--threads` the CPU thread count. `./build/lumen -h` lists all options.

## Layout

```
include/lumen/   public headers
src/             implementation
apps/            the lumen command-line program
tests/           GoogleTest unit tests
docs/            roadmap and devlog
```

## License

MIT. Built with help from Claude Code; every part is reviewed and tested before it lands.
