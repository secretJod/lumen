#pragma once

#include "lumen/backend.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace lumen {

// Symmetric int8 quantization in groups of kQ8Group consecutive weights: each group gets
// scale = max|w| / 127 and stores round(w / scale), so |w - q * scale| <= scale / 2.
struct QuantizedTensor {
    std::vector<std::int8_t> values;
    std::vector<float> scales;  // one per group

    [[nodiscard]] float dequantize(std::size_t i) const noexcept {
        return static_cast<float>(values[i]) * scales[i / static_cast<std::size_t>(kQ8Group)];
    }
};

// Throws Error if w.size() is not a multiple of kQ8Group.
[[nodiscard]] QuantizedTensor quantize_q8(std::span<const float> w);

}  // namespace lumen
