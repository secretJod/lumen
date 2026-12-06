#pragma once

// The backends this build can run: always "cpu", plus "cuda" when built with LUMEN_CUDA.

#include <string>
#include <vector>

namespace fixture {

inline std::vector<std::string> backends_under_test() {
    std::vector<std::string> names = {"cpu"};
#ifdef LUMEN_HAS_CUDA
    names.emplace_back("cuda");
#endif
    return names;
}

}  // namespace fixture
