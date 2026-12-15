// lumen-bench: greedy generation speed (median of several runs), prompt processing speed (batched
// against token by token), int8 accuracy against float32, and the time of every kernel at the model's
// shapes. Prints a table and, with --json, writes the same numbers as one JSON object.

#include "lumen/backend.hpp"
#include "lumen/config.hpp"
#include "lumen/generate.hpp"
#include "lumen/model.hpp"
#include "lumen/sampler.hpp"
#include "lumen/tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

struct Options {
    std::string model, tokenizer, json;
    std::string backend = "cuda";
    std::string prompt = "Once upon a time";
    std::vector<int> steps{64, 256};
    lumen::WeightFormat weights = lumen::WeightFormat::f32;
    int runs = 5;
    int repeat = 200;
    int prefill = 0;    // prompt tokens for the prefill timing; 0 = skip
    int accuracy = 0;   // steps for the int8 accuracy check; 0 = skip
    bool kernels = false;
    unsigned threads = 0;
};

void print_usage(std::ostream& out) {
    out << "usage: lumen-bench -m model.bin -z tokenizer.bin [options]\n"
           "  --backend <b>   cpu or cuda (default cuda)\n"
           "  --threads <n>   CPU threads, 0 = all cores (default 0)\n"
           "  --quant <q>     f32 or int8 (default f32)\n"
           "  -n <a,b,..>     step counts to time end to end, 0 = seq_len (default 64,256)\n"
           "  --runs <n>      runs per measurement; the median is reported (default 5)\n"
           "  --prefill <n>   also time an n-token prompt, batched and token by token\n"
           "  --accuracy <n>  also compare int8 with float32 over n greedy steps\n"
           "  --kernels       also time every kernel (--repeat launches each, default 200)\n"
           "  --json <path>   write the results as JSON\n";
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
        if (flag == "--kernels") {
            opt.kernels = true;
            continue;
        }
        if (i + 1 >= argc) throw lumen::Error("missing value for " + std::string(flag));
        const std::string_view value = argv[++i];
        if (flag == "-m") {
            opt.model = value;
        } else if (flag == "-z") {
            opt.tokenizer = value;
        } else if (flag == "--backend") {
            opt.backend = value;
        } else if (flag == "--json") {
            opt.json = value;
        } else if (flag == "--quant") {
            if (value != "f32" && value != "int8") throw lumen::Error("--quant must be f32 or int8");
            opt.weights = value == "int8" ? lumen::WeightFormat::int8 : lumen::WeightFormat::f32;
        } else if (flag == "--runs") {
            opt.runs = std::max(1, to_int(value));
        } else if (flag == "--repeat") {
            opt.repeat = std::max(1, to_int(value));
        } else if (flag == "--prefill") {
            opt.prefill = to_int(value);
        } else if (flag == "--accuracy") {
            opt.accuracy = to_int(value);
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

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::string json_list(const std::vector<double>& v) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < v.size(); ++i) out << (i ? ", " : "") << v[i];
    out << ']';
    return out.str();
}

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// Microseconds per call of fn, averaged over `repeat` back-to-back calls.
double time_us(lumen::Backend& b, int repeat, const std::function<void()>& fn) {
    fn();  // warm up
    b.synchronize();
    const auto start = Clock::now();
    for (int i = 0; i < repeat; ++i) fn();
    b.synchronize();
    return seconds_since(start) * 1e6 / repeat;
}

// One row per call in Transformer::forward, with how often it runs per token.
std::string kernel_table(lumen::Backend& b, const lumen::Config& c, bool q8, int repeat, int pos) {
    const auto dim = static_cast<std::size_t>(c.dim);
    const auto hidden = static_cast<std::size_t>(c.hidden_dim);
    const auto kv_dim = static_cast<std::size_t>(c.kv_dim());
    const auto vocab = static_cast<std::size_t>(c.vocab_size);
    const auto cache = static_cast<std::size_t>(c.seq_len) * kv_dim;
    const int L = c.n_layers;

    // Contents do not matter for timing; zeros keep every value finite.
    auto x = b.allocate(dim), out = b.allocate(dim), q = b.allocate(dim), norm = b.allocate(dim);
    auto h1 = b.allocate(hidden), h2 = b.allocate(hidden), logits = b.allocate(vocab);
    auto keys = b.allocate(cache), values = b.allocate(cache);
    const std::size_t big = std::max({vocab * dim, hidden * dim});
    auto wf = b.allocate(q8 ? 1 : big);
    auto wq = b.allocate(q8 ? big / 4 : 1), ws = b.allocate(q8 ? big / lumen::kQ8Group : 1);
    const lumen::QView qv{wq.view(), ws.view()};
    std::vector<float> host(vocab);

    auto mm = [&](lumen::View o, lumen::View in, int n, int d) {
        const auto size = static_cast<std::size_t>(n) * static_cast<std::size_t>(d);
        if (q8) {
            b.matmul_q8(o, in, qv.sub(0, size), n, d);
        } else {
            b.matmul(o, in, wf.sub(0, size), n, d);
        }
    };

    struct Row {
        std::string name;
        int calls;
        double us;
    };
    std::vector<Row> rows;
    auto add = [&](std::string name, int calls, const std::function<void()>& fn) {
        rows.push_back({std::move(name), calls, time_us(b, repeat, fn)});
    };
    add("embedding + rmsnorm", 1, [&] {
        if (q8) {
            b.dequantize_row(x.view(), qv, 0, c.dim);
        } else {
            b.copy(x.view(), wf.sub(0, dim));
        }
        b.rmsnorm(out.view(), x.view(), norm.view(), c.norm_eps);
    });
    add(q8 ? "q, k, v (3 matmuls)" : "qkv", L, [&] {
        if (q8) {
            mm(q.view(), x.view(), c.dim, c.dim);
            mm(out.sub(0, kv_dim), x.view(), c.dim, c.kv_dim());
            mm(h2.sub(0, kv_dim), x.view(), c.dim, c.kv_dim());
        } else {
            b.qkv(q.view(), out.sub(0, kv_dim), h2.sub(0, kv_dim), x.view(), wf.sub(0, dim * dim),
                  wf.sub(0, kv_dim * dim), wf.sub(0, kv_dim * dim), c.dim, c.dim, c.kv_dim());
        }
    });
    add("rope", L, [&] { b.rope(q.view(), out.view(), pos, c); });
    add("attention", L, [&] { b.attention(out.view(), q.view(), keys.view(), values.view(), pos, c); });
    add("matmul wo", L, [&] { mm(q.view(), x.view(), c.dim, c.dim); });
    add("add + rmsnorm", 2 * L, [&] { b.add_rmsnorm(x.view(), out.view(), norm.view(), norm.view(), c.norm_eps); });
    add(q8 ? "w1, w3 + swiglu" : "gate_up", L, [&] {
        if (q8) {
            mm(h1.view(), x.view(), c.dim, c.hidden_dim);
            mm(h2.view(), x.view(), c.dim, c.hidden_dim);
            b.swiglu(h1.view(), h2.view());
        } else {
            b.gate_up(h1.view(), h2.view(), x.view(), wf.sub(0, hidden * dim), wf.sub(0, hidden * dim), c.dim,
                      c.hidden_dim);
        }
    });
    add("matmul w2", L, [&] { mm(out.view(), h1.view(), c.hidden_dim, c.dim); });
    add("matmul classifier", 1, [&] { mm(logits.view(), x.view(), c.dim, c.vocab_size); });
    add("download logits", 1, [&] { b.download(logits.view(), host); });

    double total = 0.0;
    for (const auto& r : rows) total += r.calls * r.us;
    std::printf("kernels at position %d\n%-24s %10s %6s %10s %7s\n", pos, "kernel", "us/call", "calls", "us/token",
                "share");
    std::ostringstream js;
    js << "{\"pos\": " << pos << ", \"rows\": [";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        const double t = r.calls * r.us;
        std::printf("%-24s %10.2f %6d %10.1f %6.1f%%\n", r.name.c_str(), r.us, r.calls, t, 100.0 * t / total);
        js << (i ? ", " : "") << "{\"name\": \"" << r.name << "\", \"us\": " << r.us << ", \"calls\": " << r.calls
           << "}";
    }
    std::printf("%-24s %10s %6s %10.1f   (%.0f tok/s if run alone)\n\n", "sum", "", "", total, 1e6 / total);
    js << "], \"us_per_token\": " << total << "}";
    return js.str();
}

// A prompt of exactly n tokens (<s> included), cut from a repeated story.
std::vector<int> long_prompt(const lumen::Tokenizer& tok, int n) {
    std::string text;
    std::vector<int> tokens;
    while (static_cast<int>(tokens.size()) < n) {
        text += "Once upon a time, there was a little girl named Lily. She loved to play outside in the park "
                "with her friends. One day, she saw a big red ball under a tall tree. ";
        tokens = tok.encode(text, true, false);
    }
    tokens.resize(static_cast<std::size_t>(n));
    return tokens;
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
        const bool q8 = opt.weights == lumen::WeightFormat::int8;
        lumen::Transformer model(checkpoint, *backend, {.weights = opt.weights});
        const char* quant = q8 ? "int8" : "f32";

        std::printf("backend %s (threads %u), weights %s (%.1f MB), dim %d, hidden %d, layers %d, heads %d, "
                    "kv_heads %d, vocab %d, seq_len %d\n\n",
                    std::string(backend->name()).c_str(), opt.threads, quant, model.weight_bytes() / 1e6, config.dim,
                    config.hidden_dim, config.n_layers, config.n_heads, config.n_kv_heads, config.vocab_size,
                    config.seq_len);
        std::ostringstream js;
        js << "{\"model\": \"" << std::string(opt.model.substr(opt.model.find_last_of('/') + 1)) << "\""
           << ", \"backend\": \"" << backend->name() << "\", \"threads\": " << opt.threads << ", \"quant\": \""
           << quant << "\", \"weight_bytes\": " << model.weight_bytes() << ", \"config\": {\"dim\": " << config.dim
           << ", \"hidden_dim\": " << config.hidden_dim << ", \"n_layers\": " << config.n_layers
           << ", \"n_heads\": " << config.n_heads << ", \"n_kv_heads\": " << config.n_kv_heads
           << ", \"vocab_size\": " << config.vocab_size << ", \"seq_len\": " << config.seq_len << "}";

        js << ", \"generate\": [";
        bool first = true;
        for (int steps : opt.steps) {
            if (steps == 0 || steps > config.seq_len) steps = config.seq_len;
            std::vector<double> rates;
            int generated = 0;
            for (int run = 0; run < opt.runs; ++run) {
                lumen::Sampler sampler(lumen::SamplerConfig{.temperature = 0.0f});
                const auto stats = lumen::generate(model, tokenizer, sampler, opt.prompt, steps, nullptr);
                rates.push_back(stats.tokens_per_second());
                generated = stats.generated_tokens;
            }
            const double med = median(rates);
            std::printf("generate -n %d: %d tokens, %.1f tok/s (median of %d)\n", steps, generated, med, opt.runs);
            js << (first ? "" : ", ") << "{\"steps\": " << steps << ", \"generated\": " << generated
               << ", \"tok_s\": " << med << ", \"runs\": " << json_list(rates) << "}";
            first = false;
        }
        js << "]";

        if (opt.prefill > 0) {
            const int n = std::min(opt.prefill, config.seq_len);
            const auto tokens = long_prompt(tokenizer, n);
            std::vector<double> seq_s, bat_s;
            std::vector<float> seq_logits, bat_logits;
            for (int run = 0; run < opt.runs; ++run) {
                auto start = Clock::now();
                std::span<const float> out;
                for (int pos = 0; pos < n; ++pos) out = model.forward(tokens[static_cast<std::size_t>(pos)], pos);
                seq_s.push_back(seconds_since(start));
                seq_logits.assign(out.begin(), out.end());
                start = Clock::now();
                out = model.forward_prompt(tokens, 0);
                bat_s.push_back(seconds_since(start));
                bat_logits.assign(out.begin(), out.end());
            }
            double diff = 0.0;
            for (std::size_t i = 0; i < seq_logits.size(); ++i) {
                diff = std::max(diff, static_cast<double>(std::abs(seq_logits[i] - bat_logits[i])));
            }
            const double s = median(seq_s), bt = median(bat_s);
            std::printf("prefill %d tokens: token by token %.1f ms (%.0f tok/s), batched %.1f ms (%.0f tok/s), "
                        "%.2fx, max |logit diff| %.2g\n",
                        n, s * 1e3, n / s, bt * 1e3, n / bt, s / bt, diff);
            js << ", \"prefill\": {\"tokens\": " << n << ", \"sequential_ms\": " << s * 1e3
               << ", \"batched_ms\": " << bt * 1e3 << ", \"speedup\": " << s / bt
               << ", \"max_abs_logit_diff\": " << diff << "}";
        }

        if (opt.accuracy > 0) {
            // Teacher-forced: both models see the float32 greedy tokens, so the logits stay comparable.
            lumen::Transformer f32(checkpoint, *backend);
            lumen::Transformer i8(checkpoint, *backend, {.weights = lumen::WeightFormat::int8});
            const int steps = std::min(opt.accuracy, config.seq_len);
            auto prompt = tokenizer.encode(opt.prompt, true, false);
            std::vector<int> seq = prompt;
            double max_abs = 0.0, max_rel = 0.0;
            for (int pos = 0; pos + 1 < steps; ++pos) {
                const auto a_span = f32.forward(seq[static_cast<std::size_t>(pos)], pos);
                const std::vector<float> a(a_span.begin(), a_span.end());
                const auto b = i8.forward(seq[static_cast<std::size_t>(pos)], pos);
                double m = 0.0, e = 0.0;
                for (std::size_t i = 0; i < a.size(); ++i) {
                    m = std::max(m, static_cast<double>(std::abs(a[i])));
                    e = std::max(e, static_cast<double>(std::abs(a[i] - b[i])));
                }
                max_abs = std::max(max_abs, e);
                max_rel = std::max(max_rel, e / m);
                if (pos + 1 >= static_cast<int>(seq.size())) seq.push_back(lumen::Sampler::argmax(a));
            }
            // Free-running greedy generation with each, then the first token where they differ.
            std::vector<int> gen[2];
            for (int k = 0; k < 2; ++k) {
                lumen::Transformer& m = k == 0 ? f32 : i8;
                std::span<const float> out = m.forward_prompt(prompt, 0);
                int pos = static_cast<int>(prompt.size());
                while (true) {
                    const int next = lumen::Sampler::argmax(out);
                    if (next == lumen::Tokenizer::kBos || next == lumen::Tokenizer::kEos) break;
                    gen[k].push_back(next);
                    if (pos >= steps) break;
                    out = m.forward(next, pos++);
                }
            }
            int diverge = -1;
            for (std::size_t i = 0; i < std::max(gen[0].size(), gen[1].size()); ++i) {
                if (i >= gen[0].size() || i >= gen[1].size() || gen[0][i] != gen[1][i]) {
                    diverge = static_cast<int>(i);
                    break;
                }
            }
            std::printf("int8 vs f32 over %d steps: max abs logit error %.4f, relative to max |logit| %.4f; "
                        "greedy text %s\n",
                        steps, max_abs, max_rel,
                        diverge < 0 ? "identical" : ("differs from generated token " + std::to_string(diverge)).c_str());
            js << ", \"int8_accuracy\": {\"steps\": " << steps << ", \"max_abs_logit_error\": " << max_abs
               << ", \"max_rel_logit_error\": " << max_rel << ", \"generated\": " << gen[0].size()
               << ", \"first_divergence\": " << diverge << "}";
        }

        if (opt.kernels) {
            js << ", \"kernels\": [";
            const int positions[] = {63, config.seq_len - 1};
            for (int i = 0; i < 2; ++i) {
                js << (i ? ", " : "") << kernel_table(*backend, config, q8, opt.repeat,
                                                      std::min(positions[i], config.seq_len - 1));
            }
            js << "]";
        }
        js << "}\n";
        if (!opt.json.empty()) {
            std::ofstream(opt.json) << js.str();
        }
    } catch (const std::exception& e) {
        std::cerr << "lumen-bench: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
