#pragma once

// A file name in the temp directory that no other test uses, removed when it goes out of scope.
// ctest runs every test in its own process, so a per-process counter is not enough: under ctest -j
// two processes would pick the same name. A random part makes the name unique across processes.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>

namespace fixture {

class TempPath {
public:
    explicit TempPath(const std::string& prefix = "lumen-test")
        : path_(std::filesystem::temp_directory_path() / (prefix + "-" + unique_suffix() + ".bin")) {}
    ~TempPath() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    TempPath(const TempPath&) = delete;
    TempPath& operator=(const TempPath&) = delete;

    [[nodiscard]] const std::filesystem::path& get() const { return path_; }

private:
    static std::string unique_suffix() {
        static const std::uint64_t process_tag = [] {
            std::random_device rd;
            return (static_cast<std::uint64_t>(rd()) << 32) ^ rd();
        }();
        static std::atomic<unsigned> counter{0};
        return std::to_string(process_tag) + "-" + std::to_string(counter++);
    }

    std::filesystem::path path_;
};

}  // namespace fixture
