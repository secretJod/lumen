#include "lumen/config.hpp"

#include <sstream>

namespace lumen {

void Config::validate() const {
    auto require = [](bool ok, const char* what) {
        if (!ok) {
            throw Error(std::string("invalid model config: ") + what);
        }
    };
    require(dim > 0 && hidden_dim > 0 && n_layers > 0 && n_heads > 0 && n_kv_heads > 0 &&
                vocab_size > 0 && seq_len > 0,
            "all sizes must be positive");
    require(dim % n_heads == 0, "dim must be divisible by n_heads");
    require(n_kv_heads <= n_heads && n_heads % n_kv_heads == 0,
            "n_heads must be a multiple of n_kv_heads");
    require(head_dim() % 2 == 0, "head_dim must be even for RoPE");
}

std::string Config::to_string() const {
    std::ostringstream out;
    out << "dim=" << dim << " hidden_dim=" << hidden_dim << " layers=" << n_layers
        << " heads=" << n_heads << " kv_heads=" << n_kv_heads << " vocab=" << vocab_size
        << " seq_len=" << seq_len << " shared_classifier=" << (shared_classifier ? "yes" : "no");
    return out.str();
}

}  // namespace lumen
