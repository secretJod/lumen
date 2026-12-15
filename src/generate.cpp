#include "lumen/generate.hpp"

#include "lumen/config.hpp"

#include <algorithm>
#include <chrono>
#include <span>
#include <string>
#include <vector>

namespace lumen {

GenerationStats generate(Transformer& model, const Tokenizer& tokenizer, Sampler& sampler,
                         std::string_view prompt, int steps, const TokenCallback& on_token, bool batch_prompt) {
    const std::vector<int> prompt_tokens = tokenizer.encode(prompt, /*bos=*/true, /*eos=*/false);
    const int n_prompt = static_cast<int>(prompt_tokens.size());
    steps = std::min(steps, model.config().seq_len);
    if (n_prompt > steps) {
        throw Error("prompt has " + std::to_string(n_prompt) + " tokens, more than the " +
                    std::to_string(steps) + " steps available");
    }

    using clock = std::chrono::steady_clock;
    GenerationStats stats;
    stats.prompt_tokens = n_prompt;
    auto start = clock::now();

    std::span<const float> out;
    if (batch_prompt) {
        out = model.forward_prompt(prompt_tokens, 0);
    } else {
        for (int pos = 0; pos < n_prompt; ++pos) out = model.forward(prompt_tokens[static_cast<std::size_t>(pos)], pos);
    }
    // The logits download waited for the device, so the prompt is done here.
    auto now = clock::now();
    stats.prompt_seconds = std::chrono::duration<double>(now - start).count();
    start = now;

    std::vector<float> logits;
    int token = prompt_tokens.back();
    for (int pos = n_prompt;; ++pos) {
        logits.assign(out.begin(), out.end());
        const int next = sampler.sample(logits);
        if (next == Tokenizer::kEos || next == Tokenizer::kBos) {
            break;
        }
        ++stats.generated_tokens;
        if (on_token) {
            on_token(tokenizer.decode(token, next));
        }
        token = next;
        if (pos >= steps) {
            break;
        }
        out = model.forward(token, pos);
    }

    model.backend().synchronize();
    stats.seconds = std::chrono::duration<double>(clock::now() - start).count();
    return stats;
}

}  // namespace lumen
