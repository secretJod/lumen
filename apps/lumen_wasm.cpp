// WebAssembly entry point for the in-browser demo (docs/demo/). Built with Emscripten, see
// docs/demo/README.md. The page writes the checkpoint and tokenizer into the virtual file system,
// calls lumen_load once, then lumen_generate per prompt. Each decoded piece is sent to JavaScript
// as soon as it is produced, so the text streams exactly as in the CLI.
#include "lumen/backend.hpp"
#include "lumen/config.hpp"
#include "lumen/generate.hpp"
#include "lumen/model.hpp"
#include "lumen/sampler.hpp"
#include "lumen/tokenizer.hpp"

#include <emscripten/emscripten.h>

#include <exception>
#include <memory>
#include <string>

namespace {

struct State {
    std::unique_ptr<lumen::Checkpoint> checkpoint;
    std::unique_ptr<lumen::Tokenizer> tokenizer;
    std::unique_ptr<lumen::Backend> backend;
    std::unique_ptr<lumen::Transformer> model;
};

State& state() {
    static State s;
    return s;
}

void report_error(const char* what) {
    EM_ASM({ lumenOnError(UTF8ToString($0)); }, what);
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int lumen_load(const char* model_path, const char* tokenizer_path) {
    try {
        State& s = state();
        s.model.reset();
        s.checkpoint = std::make_unique<lumen::Checkpoint>(model_path);
        s.tokenizer = std::make_unique<lumen::Tokenizer>(tokenizer_path, s.checkpoint->config().vocab_size);
        s.backend = lumen::make_backend("cpu", 1);  // single-threaded: no pthreads in this build
        s.model = std::make_unique<lumen::Transformer>(*s.checkpoint, *s.backend, lumen::TransformerOptions{});
        return 1;
    } catch (const std::exception& e) {
        report_error(e.what());
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int lumen_generate(const char* prompt, int steps, float temperature, float top_p,
                                        unsigned seed) {
    State& s = state();
    if (!s.model) {
        report_error("model not loaded");
        return 0;
    }
    try {
        lumen::Sampler sampler(lumen::SamplerConfig{temperature, top_p, seed});
        const auto stats = lumen::generate(
            *s.model, *s.tokenizer, sampler, prompt, steps, [](std::string_view piece) {
                const std::string text(piece);
                EM_ASM({ lumenOnToken(UTF8ToString($0)); }, text.c_str());
            });
        EM_ASM({ lumenOnDone($0, $1, $2); }, stats.generated_tokens, stats.tokens_per_second(),
               stats.prompt_seconds);
        return 1;
    } catch (const std::exception& e) {
        report_error(e.what());
        return 0;
    }
}

}  // extern "C"
