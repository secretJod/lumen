# Devlog

One entry per working day: what was built, why it is shaped that way, and what to read.

## Day 1: Foundation (2026-12-01)

**Built**
- `Config` (`include/lumen/config.hpp`): model hyperparameters plus derived sizes (`head_dim`, `kv_dim`, `kv_group`). `validate()` rejects shapes the kernels can't handle, e.g. an odd head size (RoPE rotates pairs) or query heads that are not a multiple of key/value heads.
- `MappedFile`: maps a checkpoint into memory with `mmap` instead of reading it. The OS pages weights in on demand, and loading a 60 MB model costs no copy. Move-only, unmaps in its destructor.
- `View` and `Buffer` + the `Backend` interface (`backend.hpp`):
  - `View` is a (pointer, length) pair. It can point at GPU memory, so generic code never dereferences it. `sub()` is bounds-checked, including `offset + count` overflow.
  - `Buffer` owns memory that a backend allocated and hands it back on destruction. It is move-only, so a 400 MB weight tensor can't be copied by accident.
  - `Backend` lists every kernel the forward pass needs. The model will be written once against this interface; CPU and CUDA only implement kernels.
- `ThreadPool`: fixed `std::jthread` workers that run one `parallel_for` at a time; the calling thread does a share of the work too. Workers wait on a `std::condition_variable_any` with a `stop_token`, so shutdown needs no flag.
- CMake with options for sanitizers (`LUMEN_SANITIZE`) and `-Werror`; GoogleTest fetched at a pinned version and hash.
- CI: Linux (GCC) and macOS (Clang), plus a sanitizer job.

**Tests (20, all passing under ASan + UBSan)**: config validation, mmap read / missing / empty / move, `View::sub` bounds, `Buffer` ownership with a counting fake backend, thread pool coverage (every index exactly once for awkward sizes), and 2000 back-to-back jobs to catch lost wake-ups.

**Worth knowing**
- The destructor of `ThreadPool` stops and joins the workers explicitly. Members are destroyed in reverse order, so without that the mutex would be destroyed while threads still wait on it.
- `std::format` is avoided on purpose: GCC only has it from version 13, and the CUDA host compilers we target may be older.

**Read in this order**: `config.hpp` -> `mapped_file.hpp/.cpp` -> `backend.hpp` -> `thread_pool.hpp/.cpp` -> the tests.

**Next (day 2)**: the CPU kernels.

## Day 2: CPU kernels (2026-12-02)

**Built**
- `CpuBackend` (`src/cpu/cpu_backend.cpp`), the reference backend. Every later backend is tested against it.
  - `matmul`: one output row per task, rows split across the `ThreadPool`. The dot product keeps four
    separate sums so the compiler can turn it into SIMD instructions; this is where ~90% of the time goes.
  - `rmsnorm`: `x * weight / sqrt(mean(x^2) + eps)`. Safe in place (the final norm uses that).
  - `rope`: rotates each (even, odd) pair of a head by `pos * theta^(-i/head_dim)`, so relative positions
    show up as angle differences in the q.k dot product.
  - `attention`: for each head, scores against every cached key, softmax, weighted sum of values.
    Heads run in parallel. Grouped-query attention is just `kv_head = head / kv_group`.
  - `swiglu` (`silu(gate) * up`) and `add` (residual connection).
- `make_backend("cpu", threads)`: a factory, so callers depend only on the `Backend` interface.
- Every kernel checks its buffer sizes and throws `lumen::Error` instead of writing out of bounds.

**Tests (13 new, 33 total, ASan + UBSan clean)**
- `tests/reference.hpp`: each kernel written again as plain double-precision loops, sharing no code with
  the backend. The CUDA backend will reuse the same file.
- Matmul at awkward sizes (37x13 hits the non-multiple-of-4 tail), RMSNorm in place, RoPE identity at
  position 0, attention with 8 / 2 / 1 kv heads (multi-head, grouped-query, multi-query), attention at
  position 0 returns the value row exactly, and size checks that must throw.

**Worth knowing**
- Attention keeps a scratch row per head inside the backend, so one `CpuBackend` serves one model at a time.
- Found while writing tests: attention must also reject `pos >= seq_len`, not only a short cache,
  because the scratch rows are `seq_len` long. Added the check.

**Read**: `src/cpu/cpu_backend.cpp` top to bottom, then `tests/reference.hpp` next to `tests/test_cpu_kernels.cpp`.

## Day 3: Model loading and the forward pass (2026-12-02)

**Built**
- `Checkpoint` (`include/lumen/model.hpp`, `src/model.cpp`): reads the llama2.c format. A 7-int header,
  then float32 tensors in a fixed order. A negative vocab size means the output classifier is stored
  separately; otherwise it shares the token embedding. The file is memory-mapped and each tensor is a
  `std::span` into it, so loading copies nothing. A small `WeightReader` hands out the spans in order
  and throws if the file ends early.
- `Transformer`: uploads weights to a backend, allocates activations and the KV cache, and runs
  `forward(token, pos)`. The whole model is about 40 lines in `Transformer::forward`:
  1. copy the token's embedding row into `x`;
  2. per layer: `x += Wo @ attention(rope(Wq @ norm(x)), cache)` then
     `x += W2 @ (silu(W1 @ norm(x)) * (W3 @ norm(x)))`;
  3. final norm, then logits = classifier @ x.
  K and V are written straight into the cache row for `pos`, so later tokens reuse them (the KV cache).
- Token and position are range-checked.

**Tests (10 new, 43 total, ASan + UBSan clean)**
- `tests/model_fixture.hpp` writes random models in the real file format and runs an independent
  double-precision forward pass built from `reference.hpp`.
- Every logit at every step of a 10-token sequence matches the reference, for multi-head, grouped-query
  and multi-query models, with shared and separate classifiers.
- Truncated file, invalid header, tiny file, bad token and out-of-window position must all throw.
- With `LUMEN_MODEL=/path/stories15M.bin` a real checkpoint is loaded and checked for finite logits.

**Proof on the real model**: greedy decoding of stories15M from `<s>` produces
"Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day,
she saw a big, red ball in the sky." (decoded with a throwaway script; lumen's own tokenizer is day 4).

**Worth knowing**
- The tensor spans point into the mmap, so a `Checkpoint` must outlive anything that reads its spans.
  `Transformer` uploads copies, so it does not depend on the checkpoint after construction.
- llama2.c files also store precomputed RoPE tables; lumen skips them and computes RoPE in the kernel.

**Read**: `Checkpoint::Checkpoint`, then `Transformer::forward` side by side with `ReferenceModel::forward`
in `tests/model_fixture.hpp`. They compute the same thing two different ways.

## Day 4: Tokenizer (2026-12-03)

**Built**
- `Tokenizer` (`include/lumen/tokenizer.hpp`, `src/tokenizer.cpp`): reads llama2.c's `tokenizer.bin`.
  One int (max token length), then per token a float score, an int length and the bytes.
  Token 1 is `<s>`, token 2 is `</s>`, tokens 3..258 are the raw bytes `<0x00>`..`<0xFF>`.
- `encode(text, bos, eos)` works like SentencePiece BPE in llama2.c:
  1. add a leading space (the "dummy prefix") to non-empty text;
  2. split into UTF-8 characters, one token each; a character not in the vocabulary becomes its
     byte tokens (id = byte + 3), so any input can be encoded;
  3. repeatedly merge the adjacent pair whose joined piece exists and has the highest score.
  The merge loop is quadratic, which is fine for prompts.
- `decode(prev, token)` returns a token's text. After `<s>` the leading space is dropped, and
  `<0xXX>` tokens become the raw byte.
- A piece-to-id hash map of `string_view`s into the piece strings. Because of those views the class
  is move-only: a copy would point into the original's strings.
- A malformed file (short read, negative length, bad header, missing file) throws `lumen::Error`.
  Encoding a byte that has no fallback token also throws, instead of indexing past the vocabulary.

**Tests (10 new, 53 total, ASan + UBSan clean)**
- The test builds a small vocabulary in the llama2.c layout and writes it as a real file.
- Merge order, BOS/EOS flags, byte fallback (including invalid UTF-8), decode rules, round-trips
  and moving are checked; truncated and malformed files must throw.
- With `LUMEN_TOKENIZER=/path/tokenizer.bin`, "Once upon a time" encodes to `[1, 9038, 2501, 263, 931]`,
  the same ids llama2.c produces.

**Worth knowing**
- UTF-8 splitting groups a byte with the continuation bytes that follow it (at most 4), as llama2.c
  does, rather than trusting the lead byte's length. Broken input then falls back to bytes cleanly.

**Read**: `Tokenizer::encode`, then the `MergesByBestScore` test to follow one merge sequence by hand.

## Day 5: Sampler, generation loop and CLI (2026-12-04)

**Built**
- `Sampler` (`include/lumen/sampler.hpp`, `src/sampler.cpp`): greedy (temperature 0), temperature
  plus softmax, and top-p. Top-p works like llama2.c: tokens below `(1 - p) / (n - 1)` are dropped
  before sorting, the smallest prefix with mass above `p` is kept, and the coin is scaled by that mass.
  Random numbers come from llama2.c's xorshift64*, seeded by the caller, so a seed always gives the
  same tokens. Seed 0 is replaced by a fixed constant, because xorshift stays at 0 forever.
- `generate()` (`include/lumen/generate.hpp`, `src/generate.cpp`): encodes the prompt with `<s>`,
  feeds it, then samples. `steps` counts positions including the prompt, as llama2.c's `-n` does, and
  is capped at `seq_len`. It stops at `<s>` or `</s>`, passes each decoded piece to a callback, and
  returns token counts and the time spent on generated tokens (tokens/s).
- `apps/lumen_cli.cpp`, built as `lumen` (CMake option `LUMEN_BUILD_APPS`, on by default):
  `-m -z -i -n -t -p -s --threads`. Bad or missing options print the error and the usage, exit code 2.

**Changes to the first draft**
- The draft used `std::mt19937_64`; switched to xorshift64* so seeded runs can be compared with llama2.c.
- The draft's `max_tokens` counted new tokens only, so `-n 64` meant something different from llama2.c.
  It now counts steps including the prompt. A prompt longer than `steps` throws instead of being cut.
- The timer started after the forward pass that produces the first new token, so that token was
  counted but its time was not. It now starts before that pass.
- Temperature NaN and top-p NaN are rejected; empty logits throw instead of reading out of range.
- Top-p ties are broken by index, so the order does not depend on the `std::sort` implementation.

**Tests (14 new, 67 total, ASan + UBSan clean)**
- Sampler: argmax, softmax with large logits, temperature 0 is greedy, top-p never picks outside the
  nucleus and renormalises it, same seed gives the same sequence, the RNG matches llama2.c's formula,
  sampled frequencies match the probabilities, high temperature flattens.
- generate on a random model (`tests/model_fixture.hpp`): greedy output equals a hand-written
  forward/argmax loop, step limits, same seed gives the same text, a too-long prompt throws.
- With `LUMEN_MODEL` and `LUMEN_TOKENIZER` set, greedy generation on the real model is deterministic.

**Check against llama2.c** (stories15M, `-t 0 -n 64 -i "Once upon a time"`, Apple M2): identical text.

```
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was
```

llama2.c (`make run`, -O3, one thread): 123 tok/s. lumen Release: 355 tok/s with 8 threads,
286 tok/s with `--threads 1`. The numbers are not measured the same way: llama2.c divides all steps
after the first by the time, lumen only counts generated tokens. Sampled output with `-s 7`
(temperature 1, top-p 0.9) also matched llama2.c word for word.

**Read**: `Sampler::sample_top_p`, then the loop in `generate` and the `GreedyMatchesManualArgmaxLoop` test.

## Day 6: CUDA backend (2026-12-06)

**Built**
- `CudaBackend` (`src/cuda/`), CMake option `LUMEN_CUDA` (off by default). It implements every
  `Backend` call, so the forward pass runs on the GPU unchanged. `CMAKE_CUDA_ARCHITECTURES` defaults
  to 75 (T4) and can be overridden.
- Split in two files: `cuda_backend.cpp` (C++20) holds the `Backend` class and the same size checks
  as the CPU backend; `cuda_kernels.cu` (C++17, compiled by nvcc) holds the kernels and every CUDA
  call behind a plain-pointer interface (`cuda_kernels.hpp`). `backend.hpp` uses `std::span`, so
  nvcc never has to see C++20 headers.
- Every CUDA call goes through `LUMEN_CUDA_CHECK`, which throws `lumen::Error` with file, line, the
  call and `cudaGetErrorString`. Launches are checked with `cudaGetLastError`.
- Kernels: RMSNorm in one block (warp shuffles, then a shared-memory pass over warps); matmul with
  one warp per output row; RoPE with one thread per pair; attention with one block per query head,
  scores in dynamic shared memory, softmax with max subtraction, GQA through `kv_group`; SwiGLU and
  add elementwise. Memory: `cudaMalloc` + `cudaMemset` (zeroed), freed by `Buffer` through `deallocate`.
- Everything runs on the default stream, so kernels run in order and the blocking copy of the logits
  waits for them. `synchronize()` calls `cudaDeviceSynchronize`.
- `make_backend("cuda")` works only in a `LUMEN_CUDA` build; otherwise it throws an error that says
  how to enable it. With no GPU it throws too. The CLI has `--backend cpu|cuda`.
- CI: a new `linux-cuda-compile` job builds everything with nvcc in the `nvidia/cuda` container. No
  GPU there, so it only compiles.

**Changes to the first draft**
- The `lumen` target is created before `enable_language(CUDA)`, so it did not pick up the default
  architecture and CMake failed with "CUDA_ARCHITECTURES is empty". It is now set on the target.
- Warning flags and sanitizer flags are limited to C++ files; nvcc does not take them.
- GCC 13 at -O3 gave a false `-Warray-bounds` on `{"cpu"}` + `emplace_back` in the test helper, so
  the list is now built in one go.

**Tests (15 new, 70 in a CPU build, 85 in a CUDA build)**
- The kernel tests are parameterised over every backend in the build (`Kernels/cpu`, `Kernels/cuda`),
  against the double-precision reference, with the same tolerances as before. New: allocate is zeroed
  and upload/download round-trips; attention over 600 positions (more than one pass per thread).
- The forward pass is checked against the reference model on each backend, and CUDA logits are
  checked against CPU logits at all 24 positions of a random model.
- Greedy generation on CUDA gives the same text as on the CPU (random model, and stories15M when
  `LUMEN_MODEL` is set).

**Run on a Kaggle T4** (CUDA 13.0, Release, `-n 64 -t 0 -i "Once upon a time"`, stories15M):
85/85 tests pass. CPU and CUDA print the same text, identical to the Day 5 output:

```
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was
```

T4: 1659 tok/s (64 steps) and 1304 tok/s (256 steps). The Kaggle CPU (4 threads): 263 and 242 tok/s.
The kernels are not tuned: one launch per kernel, scalar loads, attention that loops over every
position in one block. Day 7 profiles and speeds this up.

**Read**: `matmul_kernel` and `attention_kernel` in `src/cuda/cuda_kernels.cu`, then `CudaLogitsMatchCpu`.

