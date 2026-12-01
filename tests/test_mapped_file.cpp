#include "lumen/config.hpp"
#include "lumen/mapped_file.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

namespace {

namespace fs = std::filesystem;

// Writes `contents` to a fresh file in the temp directory and removes it afterwards.
class TempFile {
public:
    explicit TempFile(const std::string& contents)
        : path_(fs::temp_directory_path() /
                ("lumen-test-" + std::to_string(reinterpret_cast<std::uintptr_t>(this)))) {
        std::ofstream(path_, std::ios::binary) << contents;
    }
    ~TempFile() { fs::remove(path_); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    [[nodiscard]] const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

std::string as_string(const lumen::MappedFile& f) {
    const auto bytes = f.bytes();
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

TEST(MappedFile, ReadsWholeFile) {
    const TempFile tmp("hello lumen");
    const lumen::MappedFile f(tmp.path());
    EXPECT_EQ(f.size(), 11u);
    EXPECT_EQ(as_string(f), "hello lumen");
}

TEST(MappedFile, MissingFileThrows) {
    EXPECT_THROW(lumen::MappedFile("/definitely/not/here.bin"), lumen::Error);
}

TEST(MappedFile, EmptyFileThrows) {
    const TempFile tmp("");
    EXPECT_THROW(lumen::MappedFile{tmp.path()}, lumen::Error);
}

TEST(MappedFile, MoveTransfersOwnership) {
    const TempFile tmp("abc");
    lumen::MappedFile a(tmp.path());
    lumen::MappedFile b(std::move(a));
    EXPECT_EQ(a.size(), 0u);  // NOLINT(bugprone-use-after-move): checking the moved-from state
    EXPECT_EQ(as_string(b), "abc");

    const TempFile other("xyz!");
    lumen::MappedFile c(other.path());
    c = std::move(b);
    EXPECT_EQ(as_string(c), "abc");
}

}  // namespace
