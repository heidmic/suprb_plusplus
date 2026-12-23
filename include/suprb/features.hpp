// SupRB C++ — feature schema for mixed numeric / categorical inputs.
//
// Numeric features are matched by intervals (OrderedBound). Categorical
// features are matched by a set of admissible categories (internal disjunction,
// as in GABIL, De Jong et al. 1993): the rule matches x if x_j's category is in
// the rule's mask for every categorical j. The input matrix stays a dense
// double matrix; a categorical column holds the integer codes 0..k_j-1.
// Every other value (negative, >= k_j, non-integer, NaN) is an *unknown*
// category, treated according to `UnknownCategory`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "suprb/bits.hpp"
#include "suprb/matrix.hpp"

namespace suprb {

/// How rules treat categories that were not seen during training (predict only).
enum class UnknownCategory {
    DontCare,  ///< matched only by rules that admit *every* category of that feature
    NoMatch,   ///< matched by no rule (the sample falls back to the default rule)
};

inline const char* to_string(UnknownCategory u) { return u == UnknownCategory::DontCare ? "dontcare" : "nomatch"; }
inline UnknownCategory unknown_category_from_string(const std::string& s) {
    if (s == "dontcare") return UnknownCategory::DontCare;
    if (s == "nomatch") return UnknownCategory::NoMatch;
    throw std::invalid_argument("unknown_category must be 'dontcare' or 'nomatch', got '" + s + "'");
}

// ---------------------------------------------------------------- category mask
/// Bitset over the categories 0..k-1 of one categorical feature.
struct CategoryMask {
    std::vector<uint64_t> words;
    uint32_t k = 0;

    CategoryMask() = default;
    explicit CategoryMask(uint32_t k, bool all = false) : words((k + 63) / 64, 0), k(k) {
        if (all) set_all();
    }

    bool test(uint32_t c) const { return (words[c >> 6] >> (c & 63)) & 1u; }
    void set(uint32_t c) { words[c >> 6] |= uint64_t{1} << (c & 63); }
    void reset(uint32_t c) { words[c >> 6] &= ~(uint64_t{1} << (c & 63)); }
    void flip(uint32_t c) { words[c >> 6] ^= uint64_t{1} << (c & 63); }
    void set_all() {
        for (auto& w : words) w = ~uint64_t{0};
        trim();
    }
    uint32_t count() const {
        uint32_t n = 0;
        for (uint64_t w : words) n += static_cast<uint32_t>(popcount64(w));
        return n;
    }
    bool none() const {
        for (uint64_t w : words)
            if (w) return false;
        return true;
    }
    bool all() const { return count() == k; }
    std::vector<uint32_t> members() const {
        std::vector<uint32_t> out;
        for (uint32_t c = 0; c < k; ++c)
            if (test(c)) out.push_back(c);
        return out;
    }
    bool operator==(const CategoryMask& o) const { return k == o.k && words == o.words; }
    bool operator!=(const CategoryMask& o) const { return !(*this == o); }

private:
    /// Clear the padding bits above k in the last word so that count() and
    /// operator== only see real categories.
    void trim() {
        if (k % 64 && !words.empty()) words.back() &= (uint64_t{1} << (k % 64)) - 1;
    }
};

// ---------------------------------------------------------------- schema
/// Which columns are categorical and how many categories each has. A null
/// schema pointer means "all features numeric" (the reference behaviour).
struct FeatureSchema {
    FeatureSchema() = default;
    /// `categorical[i]` is a column index with `cardinality[i] >= 1` categories.
    FeatureSchema(size_t n_features, const std::vector<size_t>& categorical, const std::vector<uint32_t>& cardinality,
                  UnknownCategory unknown = UnknownCategory::DontCare)
        : n_features(n_features), categorical(categorical), cardinality(cardinality), unknown(unknown),
          position(n_features, -1) {
        if (categorical.size() != cardinality.size())
            throw std::invalid_argument("FeatureSchema: categorical features and cardinalities differ in length");
        for (size_t p = 0; p < categorical.size(); ++p) {
            const size_t j = categorical[p];
            if (j >= n_features)
                throw std::invalid_argument("categorical feature index " + std::to_string(j) + " out of range (X has " +
                                            std::to_string(n_features) + " features)");
            if (position[j] >= 0)
                throw std::invalid_argument("categorical feature " + std::to_string(j) + " listed twice");
            if (cardinality[p] == 0)
                throw std::invalid_argument("categorical feature " + std::to_string(j) + " has no categories");
            position[j] = static_cast<int>(p);
        }
        for (size_t j = 0; j < n_features; ++j)
            if (position[j] < 0) numeric.push_back(j);
    }

    size_t n_features = 0;
    std::vector<size_t> categorical;     // column indices, in the order given
    std::vector<uint32_t> cardinality;   // per categorical feature
    UnknownCategory unknown = UnknownCategory::DontCare;
    std::vector<size_t> numeric;         // remaining column indices (ascending)
    std::vector<int> position;           // column -> index into `categorical`, -1 if numeric

    bool is_categorical(size_t j) const { return position[j] >= 0; }
    size_t n_categorical() const { return categorical.size(); }

    /// Training origins can be continuous box draws; use the nearest valid category.
    uint32_t origin_code(size_t p, double v) const {
        if (!std::isfinite(v)) v = 0.0;
        return static_cast<uint32_t>(std::clamp(std::round(v), 0.0, static_cast<double>(cardinality[p] - 1)));
    }

    /// Category code of value v for categorical feature p, or -1 if unknown.
    int64_t code(size_t p, double v) const {
        if (!(v >= 0.0) || v >= static_cast<double>(cardinality[p]) || v != std::floor(v)) return -1;
        return static_cast<int64_t>(v);
    }

    /// Volume of the numeric part of the input space (categorical columns ignored).
    double numeric_volume(const Bounds& b) const {
        double v = 1.0;
        for (size_t j : numeric) v *= (b.upper[j] - b.lower[j]);
        return v;
    }
};

using SchemaPtr = std::shared_ptr<const FeatureSchema>;

/// Measure boxes on the support of the training space. A constant numeric
/// axis is a point mass, NOT a reason to discard zero-width intervals on
/// varying axes. Keep Bounds::volume() as ordinary geometric volume.
inline double support_volume(const Bounds& box, const Bounds& space, const FeatureSchema* schema,
                             bool relative = false) {
    if (box.dims() != space.dims()) throw std::invalid_argument("volume: dimension mismatch");
    double v = 1.0;
    auto factor = [&](size_t j) {
        const double lo = space.lower[j], hi = space.upper[j];
        if (lo == hi) return box.lower[j] <= lo && lo <= box.upper[j] ? 1.0 : 0.0;
        const double width = box.upper[j] - box.lower[j];
        return relative ? width / (hi - lo) : width;
    };
    if (schema) {
        for (size_t j : schema->numeric) v *= factor(j);
    } else {
        for (size_t j = 0; j < space.dims(); ++j) v *= factor(j);
    }
    return v;
}

inline double space_volume(const Bounds& b, const FeatureSchema* schema) {
    return support_volume(b, b, schema);
}

}  // namespace suprb
