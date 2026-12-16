# Browser demo

`lumen.js` / `lumen.wasm` are the CPU backend compiled with Emscripten from `apps/lumen_wasm.cpp`:

```sh
em++ -std=c++20 -O3 -Iinclude src/*.cpp src/cpu/cpu_backend.cpp apps/lumen_wasm.cpp \
  -msimd128 -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=1GB -sENVIRONMENT=worker -sMODULARIZE=1 \
  -sEXPORT_NAME=createLumen -sEXPORTED_FUNCTIONS=_lumen_load,_lumen_generate \
  -sEXPORTED_RUNTIME_METHODS=ccall,FS -sFORCE_FILESYSTEM=1 -o docs/demo/lumen.js
```

The build is single-threaded (one-thread pool, no pthreads, so no cross-origin isolation headers are
needed on GitHub Pages). `worker.js` downloads `stories15M.bin` from Hugging Face, writes it into the
virtual file system and streams tokens to the page. `?model=<url>` loads a different checkpoint.
