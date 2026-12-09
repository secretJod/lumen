// lumen-bench: tokens per second for greedy generation, and the time of every kernel at the model's
// shapes. Each kernel runs back to back `--repeat` times and the backend is synchronised once at the
// end, so the time includes launch overhead the way it shows up inside a forward pass.

#include "lumen/backend.hpp"
#include "lumen/config.hpp"
#include "lumen/generate.hpp"
#include "lumen/model.hpp"
#include "lumen/sampler.hpp"
#include "lumen/tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

struct Options {
    std::string model, tokenizer;
    std::string backend = "cuda";
    std::string prompt = "Once upon a time";
    std::vector<int> steps{64, 256};
    int repeat = 200;
    int runs = 3;
    unsigned threads = 0;
};

void print_usage(std::ostream& out) {
    out << "usage: lumen-bench -m model.bin -z tokenizer.bin [options]\n"
           "  --backend <b>  cpu or cuda (default cuda)\n"
           "  -n <a,b,..>    step counts to time end to end (default 64,256)\n"
           "  --runs <n>     generation runs per step count; the best is reported (default 3)\n"
           "  --repeat <n>   launches per kernel timing (default 200)\n"
           "  --threads <n>  CPU threads, 0 = all cores (default 0)\n";
}

int to_int(std::string_view text) {
    int value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc() || end != text.data() + text.size() || value < 0) {
        throw lumen::Error("invalid number '" + std::string(text) + "'");
    }
    return value;
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (i + 1 >= argc) throw lumen::Error("missing value for " + std::string(flag));
        const std::string_view value = argv[++i];
        if (flag == "-m") {
            opt.model = value;
        } else if (flag == "-z") {
            opt.tokenizer = value;
        } else if (flag == "--backend") {
            opt.backend = value;
        } else if (flag == "--runs") {
            opt.runs = std::max(1, to_int(value));
        } else if (flag == "--repeat") {
            opt.repeat = std::max(1, to_int(value));
        } else if (flag == "--threads") {
            opt.threads = static_cast<unsigned>(to_int(value));
        } else if (flag == "-n") {
            opt.steps.clear();
            std::string_view rest = value;
            while (!rest.empty()) {
                const auto comma = rest.find(',');
                opt.steps.push_back(to_int(rest.substr(0, comma)));
                rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            }
        } else {
            throw lumen::Error("unknown option " + std::string(flag));
        }
    }
    if (opt.model.empty() || opt.tokenizer.empty()) throw lumen::Error("-m and -z are required");
    return opt;
}

// Microseconds per call of fn, averaged over `repeat` back-to-back calls.
double time_us(lumen::Backend& b, int repeat, const std::function<void()>& fn) {
    fn();  // warm up
    b.synchronize();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i) fn();
    b.synchronize();
    const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
    return elapsed.count() / repeat;
}

struct Row {
    std::string name;
    int per_token;  // calls in one forward pass
    double us;
};

void kernel_table(lumen::Backend& b, const lumen::Config& c, int repeat, int pos) {
    const auto dim = static_cast<std::size_t>(c.dim);
    const auto hidden = static_cast<std::size_t>(c.hidden_dim);
    const auto kv_dim = static_cast<std::size_t>(c.kv_dim());
    const auto vocab = static_cast<std::size_t>(c.vocab_size);
    const auto cache = static_cast<std::size_t>(c.seq_len) * kv_dim;
    const int L = c.n_layers;

    // Contents do not matter for timing; zeros keep every value finite.
    auto x = b.allocate(dim), out = b.allocate(dim), q = b.allocate(dim), norm = b.allocate(dim);
    auto h1 = b.allocate(hidden), h2 = b.allocate(hidden), logits = b.allocate(vocab);
    auto w_dd = b.allocate(dim * dim), w_kd = b.allocate(kv_dim * dim), w_hd = b.allocate(hidden * dim);
    auto w_vd = b.allocate(vocab * dim), keys = b.allocate(cache), values = b.allocate(cache);
    std::vector<float> host(vocab);

    std::vector<Row> rows;
    auto add = [&](std::string name, int per_token, const std::function<void()>& fn) {
        rows.push_back({std::move(name), per_token, time_us(b, repeat, fn)});
    };
    // One row per call in Transformer::forward, with how often it runs per token.
    add("embedding copy", 1, [&] { b.copy(x.view(), w_vd.sub(0, dim)); });
    add("rmsnorm", 1, [&] { b.rmsnorm(out.view(), x.view(), norm.view(), c.norm_eps); });
    add("qkv", L, [&] {
        b.qkv(q.view(), out.sub(0, kv_dim), h2.sub(0, kv_dim), x.view(), w_dd.view(), w_kd.view(), w_kd.view(), c.dim,
              c.dim, c.kv_dim());
    });
    add("rope", L, [&] { b.rope(q.view(), out.view(), pos, c); });
    add("attention pos " + std::to_string(pos), L,
        [&] { b.attention(out.view(), q.view(), keys.view(), values.view(), pos, c); });
    add("matmul wo (dim x dim)", L, [&] { b.matmul(q.view(), x.view(), w_dd.view(), c.dim, c.dim); });
    add("add + rmsnorm", 2 * L, [&] { b.add_rmsnorm(x.view(), out.view(), norm.view(), norm.view(), c.norm_eps); });
    add("gate_up (w1, w3, swiglu)", L,
        [&] { b.gate_up(h1.view(), h2.view(), x.view(), w_hd.view(), w_hd.view(), c.dim, c.hidden_dim); });
    add("matmul w2 (dim x hidden)", L,
        [&] { b.matmul(out.view(), h1.view(), w_hd.view(), c.hidden_dim, c.dim); });
    add("matmul classifier", 1, [&] { b.matmul(logits.view(), x.view(), w_vd.view(), c.dim, c.vocab_size); });
    add("download logits", 1, [&] { b.download(logits.view(), host); });

    double total = 0.0;
    for (const auto& r : rows) total += r.per_token * r.us;
    std::printf("%-30s %10s %8s %12s %7s\n", "kernel", "us/call", "calls", "us/token", "share");
    for (const auto& r : rows) {
        const double t = r.per_token * r.us;
        std::printf("%-30s %10.2f %8d %12.1f %6.1f%%\n", r.name.c_str(), r.us, r.per_token, t, 100.0 * t / total);
    }
    std::printf("%-30s %10s %8s %12.1f   (%.0f tok/s if run alone)\n\n", "sum", "", "", total, 1e6 / total);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    try {
        opt = parse_args(argc, argv);
    } catch (const lumen::Error& e) {
        std::cerr << "lumen-bench: " << e.what() << "\n\n";
        print_usage(std::cerr);
        return 2;
    }
    try {
        const lumen::Checkpoint checkpoint(opt.model);
        const lumen::Config& config = checkpoint.config();
        const lumen::Tokenizer tokenizer(opt.tokenizer, config.vocab_size);
        auto backend = lumen::make_backend(opt.backend, opt.threads);
        lumen::Transformer model(checkpoint, *backend);

        std::printf("backend %s, dim %d, hidden %d, layers %d, heads %d, vocab %d, seq_len %d\n\n",
                    std::string(backend->name()).c_str(), config.dim, config.hidden_dim, config.n_layers,
                    config.n_heads, config.vocab_size, config.seq_len);
        for (const int steps : opt.steps) {
            double best = 0.0;
            int generated = 0;
            for (int run = 0; run < opt.runs; ++run) {
                lumen::Sampler sampler(lumen::SamplerConfig{.temperature = 0.0f});
                const auto stats = lumen::generate(model, tokenizer, sampler, opt.prompt, steps, nullptr);
                best = std::max(best, stats.tokens_per_second());
                generated = stats.generated_tokens;
            }
            std::printf("generate -n %d: %d tokens, %.0f tok/s (best of %d)\n", steps, generated, best, opt.runs);
        }
        std::printf("\n");
        for (const int pos : {63, config.seq_len - 1}) {
            kernel_table(*backend, config, opt.repeat, std::min(pos, config.seq_len - 1));
        }
    } catch (const std::exception& e) {
        std::cerr << "lumen-bench: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
