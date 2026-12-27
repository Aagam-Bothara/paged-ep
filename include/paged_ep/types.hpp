#pragma once
#include <cstdint>

namespace paged_ep {

struct ExpertGeometry {
    std::uint32_t num_layers;
    std::uint32_t num_experts;
    std::uint32_t top_k;
    std::uint32_t hidden_size;
    std::uint32_t moe_intermediate_size;

    constexpr std::uint64_t params_per_expert() const {
        return 3ull * hidden_size * moe_intermediate_size;
    }
    constexpr std::uint64_t bytes_per_expert(std::uint32_t bytes_per_param) const{
        return params_per_expert() * bytes_per_param;
    }
    
};

inline constexpr ExpertGeometry kQwen3_30B{48, 128, 8, 2048, 768};

static_assert(kQwen3_30B.params_per_expert() == 4'718'592);
static_assert(kQwen3_30B.bytes_per_expert(2) == 9'437'184 );
}  // namespace paged_ep