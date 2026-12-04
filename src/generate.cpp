#include "lumen/generate.hpp"

#include "lumen/config.hpp"

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

namespace lumen {

GenerationStats generate(Transformer& model, const Tokenizer& tokenizer, Sampler& sampler,
                         std::string_view prompt, int steps, const TokenCallback& on_token) {
    const std::vector<int> prompt_tokens = tokenizer.encode(prompt, /*bos=*/true, /*eos=*/false);
    const int n_prompt = static_cast<int>(prompt_tokens.size());
    steps = std::min(steps, model.config().seq_len);
    if (n_prompt > steps) {
        throw Error("prompt has " + std::to_string(n_prompt) + " tokens, more than the " +
                    std::to_string(steps) + " steps available");
    }

    GenerationStats stats;
    stats.prompt_tokens = n_prompt;
    std::vector<float> logits;
    auto start = std::chrono::steady_clock::now();

    int token = prompt_tokens.front();
    for (int pos = 0; pos < steps; ++pos) {
        if (pos + 1 == n_prompt) {
            start = std::chrono::steady_clock::now();  // time generation only
        }
        const auto out = model.forward(token, pos);

        int next = 0;
        if (pos + 1 < n_prompt) {
            next = prompt_tokens[static_cast<std::size_t>(pos) + 1];  // still reading the prompt
        } else {
            logits.assign(out.begin(), out.end());
            next = sampler.sample(logits);
            if (next == Tokenizer::kEos || next == Tokenizer::kBos) {
                break;
            }
            ++stats.generated_tokens;
            if (on_token) {
                on_token(tokenizer.decode(token, next));
            }
        }
        token = next;
    }

    model.backend().synchronize();
    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return stats;
}

}  // namespace lumen
