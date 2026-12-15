#include "lumen/quant.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace lumen {

QuantizedTensor quantize_q8(std::span<const float> w) {
    constexpr auto g = static_cast<std::size_t>(kQ8Group);
    if (w.size() % g != 0) {
        throw Error("int8 quantization needs a multiple of " + std::to_string(kQ8Group) + " weights, got " +
                    std::to_string(w.size()));
    }
    QuantizedTensor out;
    out.values.resize(w.size());
    out.scales.resize(w.size() / g);
    for (std::size_t group = 0; group < out.scales.size(); ++group) {
        const auto block = w.subspan(group * g, g);
        float max_abs = 0.0f;
        for (const float v : block) max_abs = std::max(max_abs, std::abs(v));
        const float scale = max_abs / 127.0f;
        out.scales[group] = scale;
        for (std::size_t i = 0; i < g; ++i) {
            const float q = scale > 0.0f ? std::round(block[i] / scale) : 0.0f;
            out.values[group * g + i] = static_cast<std::int8_t>(std::clamp(q, -127.0f, 127.0f));
        }
    }
    return out;
}

}  // namespace lumen
