// Runs lumen (compiled to WebAssembly) off the main thread and streams tokens back.
// ?model=<url> overrides the checkpoint (used for local testing).
const MODEL_URL = new URLSearchParams(self.location.search).get("model") || "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin";

self.lumenOnToken = (piece) => postMessage({ type: "token", piece });
self.lumenOnDone = (tokens, tps, promptSeconds) => postMessage({ type: "done", tokens, tps, promptSeconds });
self.lumenOnError = (message) => postMessage({ type: "error", message });

importScripts("lumen.js");

let lumen = null;

async function fetchWithProgress(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${label}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    postMessage({ type: "progress", label, got, total });
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

async function load() {
  lumen = await createLumen();
  const [model, tok] = await Promise.all([
    fetchWithProgress(MODEL_URL, "model"),
    fetchWithProgress("tokenizer.bin", "tokenizer"),
  ]);
  lumen.FS.writeFile("/model.bin", model);
  lumen.FS.writeFile("/tokenizer.bin", tok);
  const ok = lumen.ccall("lumen_load", "number", ["string", "string"], ["/model.bin", "/tokenizer.bin"]);
  if (ok) postMessage({ type: "ready" });
}

onmessage = (e) => {
  const m = e.data;
  if (m.type === "load") {
    load().catch((err) => postMessage({ type: "error", message: String(err.message || err) }));
  } else if (m.type === "generate") {
    lumen.ccall("lumen_generate", "number", ["string", "number", "number", "number", "number"],
      [m.prompt, m.steps, m.temperature, m.topP, m.seed >>> 0]);
  }
};
