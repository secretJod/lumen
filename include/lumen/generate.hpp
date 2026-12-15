#pragma once

#include "lumen/model.hpp"
#include "lumen/sampler.hpp"
#include "lumen/tokenizer.hpp"

#include <functional>
#include <string_view>

namespace lumen {

struct GenerationStats {
    int prompt_tokens = 0;     // including <s>
    int generated_tokens = 0;
    double prompt_seconds = 0.0;  // time to process the prompt
    double seconds = 0.0;      // time for the generated tokens only (after the prompt)

    [[nodiscard]] double tokens_per_second() const noexcept {
        return seconds > 0.0 ? generated_tokens / seconds : 0.0;
    }
};

// Receives each piece of decoded text as soon as it is produced.
using TokenCallback = std::function<void(std::string_view piece)>;

// Encodes the prompt with <s>, feeds it, then samples new tokens. Like llama2.c, `steps` counts
// positions including the prompt, so at most steps - prompt_tokens + 1 tokens are generated; it is
// capped at the model's seq_len. Stops early when <s> or </s> is sampled. Only generated tokens
// reach on_token. Throws Error if the prompt does not fit in steps or the context window.
// batch_prompt runs the prompt through Transformer::forward_prompt instead of one token at a time.
GenerationStats generate(Transformer& model, const Tokenizer& tokenizer, Sampler& sampler,
                         std::string_view prompt, int steps, const TokenCallback& on_token,
                         bool batch_prompt = true);

}  // namespace lumen
