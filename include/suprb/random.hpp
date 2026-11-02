// SupRB C++ — portable, reproducible random number generation.
//
// std::normal_distribution & co. are implementation-defined, i.e. the same seed
// yields different streams on libstdc++, libc++ and MSVC. To keep runs
// reproducible across platforms, all distributions are implemented here on top
// of xoshiro256** (seeded via splitmix64).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "suprb/portable_math.hpp"

namespace suprb {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

class Rng {
public:
    explicit Rng(uint64_t seed = 0) { this->seed(seed); }

    void seed(uint64_t seed) {
        uint64_t s = seed;
        for (auto& w : s_) w = splitmix64(s);
        has_spare_ = false;
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    /// Uniform in [0, 1).
    double random() { return static_cast<double>(next_u64() >> 11) * 0x1.0p-53; }

    /// Uniform in [lo, hi).
    double uniform(double lo, double hi) { return lo + (hi - lo) * random(); }

    /// Normal distribution (Marsaglia polar method).
    double normal(double mean = 0.0, double sd = 1.0) {
        if (has_spare_) {
            has_spare_ = false;
            return mean + sd * spare_;
        }
        double u, v, s;
        do {
            u = 2.0 * random() - 1.0;
            v = 2.0 * random() - 1.0;
            s = u * u + v * v;
        } while (s >= 1.0 || s == 0.0);
        const double f = std::sqrt(-2.0 * pmath::log(s) / s);
        spare_ = v * f;
        has_spare_ = true;
        return mean + sd * u * f;
    }

    /// Half-normal distribution with the given scale (= |N(0, scale)|),
    /// equivalent to scipy.stats.halfnorm.rvs(scale=scale).
    double halfnormal(double scale) { return std::abs(normal(0.0, scale)); }

    /// Unbiased integer in [0, n) (Lemire's method).
    uint64_t integers(uint64_t n) {
        if (n == 0) throw std::invalid_argument("Rng::integers: n must be > 0");
        uint64_t x = next_u64();
        uint64_t hi = 0;
        uint64_t l = mul128(x, n, hi);
        if (l < n) {
            const uint64_t t = (0 - n) % n;
            while (l < t) {
                x = next_u64();
                l = mul128(x, n, hi);
            }
        }
        return hi;
    }

    /// Fisher–Yates shuffle.
    template <class T>
    void shuffle(std::vector<T>& v) {
        for (size_t i = v.size(); i > 1; --i) {
            const size_t j = static_cast<size_t>(integers(i));
            std::swap(v[i - 1], v[j]);
        }
    }

    /// `size` indices drawn with replacement from [0, n).
    std::vector<size_t> choice(size_t n, size_t size) {
        std::vector<size_t> out(size);
        for (auto& o : out) o = static_cast<size_t>(integers(n));
        return out;
    }

    /// `size` distinct indices from [0, n) (partial Fisher–Yates).
    std::vector<size_t> choice_without_replacement(size_t n, size_t size) {
        if (size > n) throw std::invalid_argument("choice_without_replacement: size > n");
        std::vector<size_t> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        for (size_t i = 0; i < size; ++i) {
            const size_t j = i + static_cast<size_t>(integers(n - i));
            std::swap(idx[i], idx[j]);
        }
        idx.resize(size);
        return idx;
    }

    /// `size` indices drawn with replacement, proportional to non-negative weights.
    /// Falls back to uniform sampling if all weights are zero.
    std::vector<size_t> weighted_choice(const std::vector<double>& weights, size_t size) {
        std::vector<double> cdf(weights.size());
        double total = 0.0;
        for (size_t i = 0; i < weights.size(); ++i) {
            const double w = weights[i];
            if (w < 0 || std::isnan(w)) throw std::invalid_argument("weighted_choice: negative or NaN weight");
            total += w;
            cdf[i] = total;
        }
        if (weights.empty()) throw std::invalid_argument("weighted_choice: empty weights");
        if (!(total > 0) || !std::isfinite(total)) return choice(weights.size(), size);
        std::vector<size_t> out(size);
        for (auto& o : out) {
            const double r = random() * total;
            o = static_cast<size_t>(std::upper_bound(cdf.begin(), cdf.end(), r) - cdf.begin());
            if (o >= weights.size()) o = weights.size() - 1;
        }
        return out;
    }

    /// Derive `n` independent child seeds (analogous to numpy's SeedSequence.spawn).
    std::vector<uint64_t> spawn_seeds(size_t n) {
        std::vector<uint64_t> seeds(n);
        for (auto& s : seeds) {
            uint64_t x = next_u64();
            s = splitmix64(x);
        }
        return seeds;
    }

private:
    /// Full 64x64 -> 128-bit product; returns the low half, `hi` gets the high
    /// half. Pure 32-bit arithmetic, so every compiler (incl. MSVC, which has no
    /// __int128) produces the same integer stream.
    static uint64_t mul128(uint64_t a, uint64_t b, uint64_t& hi) {
        const uint64_t a_lo = a & 0xFFFFFFFFULL, a_hi = a >> 32;
        const uint64_t b_lo = b & 0xFFFFFFFFULL, b_hi = b >> 32;
        const uint64_t p0 = a_lo * b_lo;
        const uint64_t p1 = a_lo * b_hi;
        const uint64_t p2 = a_hi * b_lo;
        const uint64_t p3 = a_hi * b_hi;
        const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
        hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
        return (mid << 32) | (p0 & 0xFFFFFFFFULL);
    }

    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    uint64_t s_[4]{};
    bool has_spare_ = false;
    double spare_ = 0.0;
};

}  // namespace suprb
