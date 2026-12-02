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
