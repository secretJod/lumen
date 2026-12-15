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

## Day 7: CUDA performance (2026-12-09)

**Measured first** (Day 6 kernels on a Kaggle T4, nsys and a new `lumen-bench`, stories15M, 256 steps)
- The classifier matmul (32000 x 288) takes 140 us per token. That is 37 MB of weights at about
  260 GB/s, close to what a T4 can read, so it is the floor.
- The other 86 launches per token are tiny (288 or 768 rows) and each takes about 3 us, mostly launch
  and scheduling cost. Together they cost more than the classifier.
- Attention ran one block per head, so 6 blocks on a 40-SM GPU, with the value sum done serially per
  thread: 15-22 us per call at 255 positions.
- The logits download (128 KB from pageable memory) took 45 us.
- There was already only one host wait per token (the logits download), so there was nothing to gain there.

**Built**
- `lumen-bench` (`apps/lumen_bench.cpp`): best-of-N tok/s for greedy generation, then a table of
  every call in the forward pass at the model's shapes (us per call, calls per token, share). Each
  kernel runs `--repeat` times back to back with one synchronize at the end, so launch cost counts as
  it does in a real pass. It uses only the public API, so it also runs on the CPU.
- Three fused steps on `Backend`, each with a default implementation built from the existing kernels
  (so the CPU backend did not change): `qkv` (three matmuls over the same input), `gate_up`
  (w1, w3 and SwiGLU) and `add_rmsnorm` (residual add, then the next norm; the output may alias
  either input). CUDA does each in one launch. The forward pass now makes 57 launches per token
  instead of 88.
- Attention is split over positions: block (head, chunk of 32 positions) writes its max, sum of
  exponentials and weighted value sum, and a second kernel combines the chunks (the usual split
  softmax). Every head now uses many blocks, and the old limit of 12288 positions (all scores in
  one block's shared memory) is gone.
- Matmul loads 16 bytes per lane when `n % 4 == 0` and both pointers are 16-byte aligned, and falls
  back to scalar loads otherwise.
- `cuda::Device` owns a non-blocking stream that all work goes to, a pinned staging buffer for
  downloads (45 to 23 us for the logits), and the attention scratch buffer, which is sized up front
  for 2048 positions so it is never reallocated during a normal run.

**What did not help**
- CUDA graphs. With the Backend interface the position and the KV-cache row change every token, so
  the pass has to be captured again and the executable graph updated each time. Capture, update,
  destroy and launch cost about 115 us per token, more than they saved: 1580 against 1865 tok/s
  without graphs. Removed. To make graphs pay off, the position would have to live in device
  memory so one graph could be replayed unchanged; that is a bigger interface change, left for later.
- The first fused matmul took an array of three (out, weight) pairs and indexed it with the segment
  number. The dynamic index put the kernel arguments in local memory and the classifier went from
  147 to 258 us. Plain matmul has its own kernel again, and the qkv kernel chooses pointers with
  branches.
- float4 loads made no difference to the classifier (already at bandwidth); they are kept because
  they do not hurt and cut instructions for the small matmuls.
- Splitting attention alone, before fusion, did not change end-to-end speed. The value loop was
  waiting on one load at a time until it was unrolled.

**Tests (6 new, 76 in a CPU build, 97 in a CUDA build; ASan + UBSan clean)**
- Matmul on the 4-wide and scalar paths: `n % 4 != 0`, views one float into a buffer (misaligned), n = 4.
- `qkv`, `gate_up` and `add_rmsnorm` against the reference, including odd and misaligned sizes and
  the add_rmsnorm output aliasing x and y.
- Attention with head_dim 48 (not a multiple of 32) and 320 (wider than the block), ending in a
  partial chunk, and attention over 13000 positions (beyond the old shared-memory limit).

**Run on a Kaggle T4** (CUDA 13.0, Release, stories15M, `-t 0 -i "Once upon a time"`). The Day 6 commit
(43f3e0e) and this one were built in the same session and run alternately, five times each:

| steps | Day 6 tok/s (median) | Day 7 tok/s (median) | change |
|---|---|---|---|
| 64 | 1328 | 1452 | +9% |
| 256 | 1440 | 1714 | +19% |

Kaggle numbers vary by 10-20% between sessions (Day 6 measured 1659 and 1304 on another day), so only
numbers from the same session are compared. Under nsys at 256 steps, total GPU kernel time went from
149 ms to 126 ms. All 97 tests pass on the T4, and CPU, Day 6 CUDA and Day 7 CUDA print the same text at
64 and at 256 steps.

`lumen-bench` per token on the T4 (attention at position 255):

| kernel | us/call | calls | us/token |
|---|---|---|---|
| matmul classifier | 146.9 | 1 | 146.9 |
| attention (split + combine) | 10.9 | 6 | 65.1 |
| add + rmsnorm | 2.8 | 12 | 33.4 |
| gate_up (w1, w3, SwiGLU) | 4.0 | 6 | 24.0 |
| download logits | 23.2 | 1 | 23.2 |
| matmul w2 | 3.6 | 6 | 21.4 |
| qkv | 3.2 | 6 | 18.9 |
| rope | 2.8 | 6 | 17.0 |
| matmul wo | 2.8 | 6 | 16.7 |
| embedding copy + first rmsnorm | 6.0 | 1 | 6.0 |
| sum | | | 372.5 (2684 tok/s if the host cost nothing) |

The gap between 2684 and the measured ~1700 tok/s is the host side: the launches themselves, argmax
over 32000 logits and decoding. The classifier is now 40% of the GPU time and cannot get much faster
in fp32; int8 weights (day 9+) are the next real step.

**Read**: `attention_chunk_kernel` and `qkv_kernel` in `src/cuda/cuda_kernels.cu`, then the forward
loop in `src/model.cpp`.


## Day 8: Benchmarks and results page (2026-12-15)

**Built**
- `lumen-bench` reports the median of `--runs` runs (it reported the best before), takes `--quant`,
  `--prefill <n>` (a long prompt batched against token by token), `--accuracy <n>` (int8 against float32)
  and `--kernels`, and writes everything as JSON with `--json`.
- One Kaggle run builds the branch with CUDA, runs every test with a real model, compares greedy text
  with llama2.c's `run.c` and runs the whole benchmark matrix: stories15M, 42M and 110M; CPU with 1, 2 and 4
  threads; T4 in float32 and int8. The results are in `docs/results/`.
- `docs/index.html`: a static page (no build step, inline SVG charts) that reads those JSON files. It is
  served by GitHub Pages from `/docs`.
- Fixed: under `ctest -j` the Checkpoint and Transformer tests wrote the same temp file. Each test runs
  in its own process, so the per-process counter in the name was 0 everywhere. `tests/temp_path.hpp`
  adds a random per-process part to the name.

**Numbers** (Kaggle: 4 vCPUs, Xeon @ 2.00GHz, Tesla T4, CUDA 13.0; greedy, "Once upon a time", tok/s, median):

| model | CPU 1 thr | CPU 2 thr | CPU 4 thr | T4 f32 | T4 int8 |
|---|---|---|---|---|---|
| stories15M, 256 steps | 144 | 212 | 249 | 1973 | 2364 |
| stories42M, 256 steps | 48 | 84 | 106 | 1044 | 1703 |
| stories110M, 256 steps | 19 | 33 | 43 | 466 | 902 |

On the T4 the 15M model is 8x faster than four CPU threads, the 110M model 11x.

**Correctness**: for all three models, greedy text over 256 steps is identical to llama2.c on the CPU
and on CUDA, with the prompt batched and token by token.

**What did not help / caveats**
- The 15M T4 number (1973 tok/s) is higher than Day 7's 1714. Part of that is Kaggle variance between
  sessions, part is a change in what is timed: `generate()` now starts the generation clock after the
  whole prompt, so the forward pass of the last prompt token is no longer counted.
- Two threads give 1.5x and four 1.7x over one: the Kaggle machine has 2 physical cores (4 vCPUs) and
  the matmuls are memory bound.

**Read**: `apps/lumen_bench.cpp`, `docs/index.html`.

## Day 9: int8 weight quantization (2026-12-15)

**Built**
- `quantize_q8` (`include/lumen/quant.hpp`): symmetric int8 in groups of 32 weights, scale = max|w| / 127,
  so every weight is within half a step. `TransformerOptions{.weights = WeightFormat::int8}` quantizes
  every matrix at load time (attention, feed-forward, embedding, classifier); RMSNorm weights stay float.
- `Backend::matmul_q8` and `dequantize_row` (the embedding lookup). `QView` is an int8 matrix: the values
  packed in a float `Buffer` plus one scale per group, so the memory model did not change.
- CPU: a row is dequantized into a per-thread scratch row, then the usual dot product. CUDA: one warp per
  row, each lane loads a `char4` and a `float4` of x; 8 lanes share a scale.
- `lumen --quant int8`, `lumen-bench --quant int8 --accuracy 256`.

**Results on the T4** (accuracy: both models fed the float32 greedy tokens for 256 steps):

| model | weights MB | T4 tok/s (256 steps) | CPU 4 thr tok/s | max abs logit error | relative to max logit | greedy text |
|---|---|---|---|---|---|---|
| stories15M | 60.8 → 17.1 | 1973 → 2364 | 249 → 209 | 0.41 | 2.1% | differs from generated token 94 |
| stories42M | 166.8 → 46.9 | 1044 → 1703 | 106 → 93 | 0.32 | 1.7% | differs from generated token 156 |
| stories110M | 438.1 → 123.3 | 466 → 902 | 43 → 40 | 0.27 | 1.6% | differs from generated token 101 |

int8 text is not identical to float32: it follows the same story for about 100 tokens and then picks a
different word where two were close. The texts are in `docs/results/text_*.json`.

**What did not help**
- int8 is slower on the CPU (209 against 249 tok/s for 15M). Dequantizing a row into scratch and then
  calling the float dot product costs more than the smaller reads save at this size; a fused int8 dot
  product would be needed. It was kept this way because the single-token and batched paths then compute
  exactly the same numbers.
- On the T4 the int8 path gives up the fused qkv and gate_up kernels (3 and 2 launches instead of 1), so
  the 15M gain (+20%) is smaller than the classifier alone (147 to 59 us) suggests. For 42M and 110M,
  where the weights dominate, it is +63% and +94%.

**Read**: `src/quant.cpp`, `matmul_q8_kernel` in `src/cuda/cuda_kernels.cu`, `Transformer::mm` in `src/model.cpp`.

## Day 10: Batched prompt processing (2026-12-15)

**Built**
- `Transformer::forward_prompt(tokens, pos0)`: runs the prompt in batches of up to 128 tokens. Each
  matrix multiply becomes matrix-matrix (`matmul_batch`, `matmul_q8_batch`), k and v go straight into
  the KV-cache rows (they are contiguous for consecutive positions), and attention is causal within the
  batch (`attention_batch`: row t sees positions up to pos0 + t). Only the last token's logits are
  computed. `generate()` uses it by default; `lumen --prefill token` turns it off.
- Backend defaults loop over the single-token kernels, so a backend only overrides what pays. CPU:
  `matmul_batch` reuses each weight row for every token while it is in cache, with the same dot product,
  so results are bit for bit identical to token by token. CUDA: a warp per weight row serves 8 tokens per
  pass over the row; RMSNorm, RoPE and the split attention take the batch as another grid dimension.

**Results** (long prompt, batched vs token by token, logits of the last prompt token compared):

| model | backend | tokens | token by token | batched | speedup | max abs logit diff |
|---|---|---|---|---|---|---|
| stories15M | T4 f32 | 256 | 119.7 ms | 11.0 ms | 10.9x | 5e-6 |
| stories42M | T4 f32 | 512 | 476 ms | 63.5 ms | 7.5x | 5e-6 |
| stories110M | T4 f32 | 512 | 1089 ms | 211 ms | 5.2x | 4e-6 |
| stories15M | CPU 4 thr | 256 | 1039 ms | 232 ms | 4.5x | 0 |
| stories110M | CPU 4 thr | 512 | 12267 ms | 4821 ms | 2.5x | 0 |

Greedy text with batched and token-by-token prompts is identical for all models on both backends, in
float32 and int8.

**What did not help / limits**
- The CUDA batched matmul is a simple warp-per-row kernel with 8 tokens per pass, not a tiled GEMM
  with shared memory; the speedup falls with model size (10.9x to 5.2x) because the larger matrices are
  no longer launch bound and the kernel is far from the T4's compute peak. A tiled kernel (or cuBLAS)
  is the next step.
- Attention for the batch is still the per-token split kernel over a 3D grid; it does not share key
  loads between the tokens of a batch.

**Tests (Days 9 and 10: 17 new in a CPU build, 26 in a CUDA build; 93 in a CPU build, ASan + UBSan clean, also under ctest -j 8; 123 in a CUDA build on the T4)**
- Quantizer error bound, zero groups, ±127 extremes, bad sizes; `matmul_q8` against a double reference
  for sizes up to 1376 and a misaligned input; `dequantize_row`; CUDA against CPU on a 32000x288 matrix.
- int8 model logits within 3% of float32 on a random model, int8 CPU vs CUDA logits, memory less than a
  third, rejects dims not divisible by 32.
- Every batched kernel against the loop of single-token kernels (attention across a chunk boundary);
  `forward_prompt` against `forward()` with batch chunks of 128, 5 and 1, f32 and int8, including the
  tokens after the prompt (checks the KV cache); bad prompts rejected.
- Real model (LUMEN_MODEL): int8 logits close and greedy text reported; batched and token-by-token
  greedy text identical on every backend.

**Read**: `Transformer::forward_prompt` in `src/model.cpp`, then `matmul_batch_kernel` in `src/cuda/cuda_kernels.cu`.
