#pragma once

// The backends this build can run: always "cpu", plus "cuda" when built with LUMEN_CUDA.

#include <string>
#include <vector>

namespace fixture {

inline std::vector<std::string> backends_under_test() {
    // Built in one go: {"cpu"} + emplace_back trips a GCC 13 -Warray-bounds false positive at -O3.
#ifdef LUMEN_HAS_CUDA
    return {"cpu", "cuda"};
#else
    return {"cpu"};
#endif
}

}  // namespace fixture
