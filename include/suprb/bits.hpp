// SupRB C++ — small bit-manipulation helpers shared by the match sets
// (Rule::match_bits, coverage in SupRB) and the category masks.
#pragma once

#include <cstdint>

namespace suprb {

/// Number of set bits in a 64-bit word.
inline int popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    for (; x; x &= x - 1) ++c;  // clear the lowest set bit until none is left
    return c;
#endif
}

}  // namespace suprb
