// lumen: generate text from a llama2.c checkpoint and tokenizer.

#include "lumen/backend.hpp"
#include "lumen/config.hpp"
#include "lumen/generate.hpp"
#include "lumen/model.hpp"
#include "lumen/sampler.hpp"
#include "lumen/tokenizer.hpp"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>

namespace {

void print_usage(std::ostream& out) {
    out << "usage: lumen -m model.bin -z tokenizer.bin [options]\n"
           "  -m <path>      llama2.c checkpoint (required)\n"
           "  -z <path>      tokenizer.bin (required)\n"
           "  -i <text>      prompt (default: empty)\n"
           "  -n <int>       steps, prompt included, as in llama2.c; 0 = seq_len (default 256)\n"
           "  -t <float>     temperature, 0 = greedy (default 1.0)\n"
           "  -p <float>     top-p, <= 0 or >= 1 disables it (default 0.9)\n"
           "  -s <int>       random seed (default 42)\n"
           "  --backend <b>  cpu or cuda (default cpu)\n"
           "  --threads <n>  CPU threads, 0 = all cores (default 0)\n"
           "  --quant <q>    weights: f32 or int8 (quantized at load time) (default f32)\n"
           "  --prefill <p>  prompt processing: batch or token (one token at a time) (default batch)\n"
           "  -h, --help     show this help\n";
}

struct Options {
    std::string model, tokenizer, prompt;
    std::string backend = "cpu";
    int steps = 256;
    lumen::SamplerConfig sampler;
    unsigned threads = 0;
    lumen::TransformerOptions transformer;
    bool batch_prompt = true;
};

template <typename T>
T parse_number(std::string_view flag, std::string_view text) {
    T value{};
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc() || end != text.data() + text.size()) {
        throw lumen::Error("invalid value '" + std::string(text) + "' for " + std::string(flag));
    }
    return value;
}

// strtof instead of from_chars<float>: Apple Clang's libc++ lacks the floating-point overload.
float parse_float(std::string_view flag, const std::string& text) {
    char* end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size()) {
        throw lumen::Error("invalid value '" + text + "' for " + std::string(flag));
    }
    return value;
}

// Returns false if help was requested.
bool parse_args(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "-h" || flag == "--help") {
            return false;
        }
        if (i + 1 >= argc) {
            throw lumen::Error("missing value for " + std::string(flag));
        }
        const std::string value = argv[++i];
        if (flag == "-m") {
            opt.model = value;
        } else if (flag == "-z") {
            opt.tokenizer = value;
        } else if (flag == "-i") {
            opt.prompt = value;
        } else if (flag == "-n") {
            opt.steps = parse_number<int>(flag, value);
        } else if (flag == "-t") {
            opt.sampler.temperature = parse_float(flag, value);
        } else if (flag == "-p") {
            opt.sampler.top_p = parse_float(flag, value);
        } else if (flag == "-s") {
            opt.sampler.seed = parse_number<std::uint64_t>(flag, value);
        } else if (flag == "--backend") {
            if (value != "cpu" && value != "cuda") {
                throw lumen::Error("--backend must be cpu or cuda, not '" + value + "'");
            }
            opt.backend = value;
        } else if (flag == "--quant") {
            if (value != "f32" && value != "int8") throw lumen::Error("--quant must be f32 or int8, not '" + value + "'");
            opt.transformer.weights = value == "int8" ? lumen::WeightFormat::int8 : lumen::WeightFormat::f32;
        } else if (flag == "--prefill") {
            if (value != "batch" && value != "token") {
                throw lumen::Error("--prefill must be batch or token, not '" + value + "'");
            }
            opt.batch_prompt = value == "batch";
        } else if (flag == "--threads") {
            opt.threads = parse_number<unsigned>(flag, value);
        } else {
            throw lumen::Error("unknown option " + std::string(flag));
        }
    }
    if (opt.model.empty() || opt.tokenizer.empty()) {
        throw lumen::Error("-m and -z are required");
    }
    if (opt.steps < 0) {
        throw lumen::Error("-n must be >= 0");
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    try {
        if (!parse_args(argc, argv, opt)) {
            print_usage(std::cout);
            return 0;
        }
    } catch (const lumen::Error& e) {
        std::cerr << "lumen: " << e.what() << "\n\n";
        print_usage(std::cerr);
        return 2;
    }

    try {
        const lumen::Checkpoint checkpoint(opt.model);
        const lumen::Config& config = checkpoint.config();
        const lumen::Tokenizer tokenizer(opt.tokenizer, config.vocab_size);
        auto backend = lumen::make_backend(opt.backend, opt.threads);
        lumen::Transformer model(checkpoint, *backend, opt.transformer);
        lumen::Sampler sampler(opt.sampler);

        const int steps = opt.steps == 0 ? config.seq_len : opt.steps;
        std::cout << opt.prompt << std::flush;  // generated pieces continue the prompt
        const auto stats = lumen::generate(model, tokenizer, sampler, opt.prompt, steps,
                                           [](std::string_view piece) { std::cout << piece << std::flush; },
                                           opt.batch_prompt);
        std::cout << '\n';
        std::cerr << "generated " << stats.generated_tokens << " tokens, " << stats.tokens_per_second()
                  << " tok/s (" << backend->name() << ")\n";
    } catch (const std::exception& e) {
        std::cerr << "lumen: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
