// SupRB C++ — what happened to the samples of a predict() call, and how inputs
// outside the training input space are treated.
//
// A sample can be special in two independent ways:
//   * unmatched: no rule of the model matches it, so the default rule predicts it
//     (this also happens inside the input space, between rules);
//   * out of bounds / unknown category: a numeric feature lies outside the
//     training input space (by more than the tolerance), or a categorical
//     feature holds an unknown code.
// Both are reported separately; neither implies the other.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "suprb/features.hpp"
#include "suprb/matrix.hpp"

namespace suprb {

// ---------------------------------------------------------------- out-of-bounds policy
/// Treatment of samples outside the input space by more than the tolerance.
enum class OutOfBounds {
    Default,      // straight to the default rule (no rule is matched)
    Clamp,        // clamp the sample to the input space; match and evaluate there (constant continuation)
    Extrapolate,  // match the clamped sample, evaluate the local models at the real sample
};

inline std::string to_string(OutOfBounds o) {
    switch (o) {
        case OutOfBounds::Clamp: return "clamp";
        case OutOfBounds::Extrapolate: return "extrapolate";
        default: return "default";
    }
}
inline OutOfBounds out_of_bounds_from_string(const std::string& s) {
    if (s == "default") return OutOfBounds::Default;
    if (s == "clamp") return OutOfBounds::Clamp;
    if (s == "extrapolate") return OutOfBounds::Extrapolate;
    throw std::invalid_argument("out_of_bounds must be 'default', 'clamp' or 'extrapolate', got '" + s + "'");
}

/// How predict() treats numeric inputs outside the training input space [lo, hi].
///
/// Per feature, values within `tolerance * (hi - lo)` (plus a few ulps for
/// floating-point noise) of the input space are clamped for matching only and
/// the local models are evaluated at the real value; such samples are not
/// reported. Samples further outside are reported as out of bounds and handled
/// according to `mode`. Categorical features are not affected.
struct BoundsPolicy {
    double tolerance = 0.005;  // fraction of each feature's range
    OutOfBounds mode = OutOfBounds::Default;

    /// Throws std::invalid_argument unless tolerance is finite and >= 0.
    void validate() const;
};

// ---------------------------------------------------------------- report
/// Row indices (ascending) of the samples of one predict() call that were handled specially.
struct PredictionReport {
    size_t n_samples = 0;
    std::vector<uint32_t> unmatched;         // no rule matched: predicted by the default rule
    std::vector<uint32_t> out_of_bounds;     // >= 1 numeric feature outside the input space (beyond tolerance)
    std::vector<uint32_t> unknown_category;  // >= 1 categorical feature with an unknown code
    std::vector<size_t> out_of_bounds_per_feature;  // per column: samples outside (beyond tolerance)

    bool empty() const { return unmatched.empty() && out_of_bounds.empty() && unknown_category.empty(); }
    /// One sentence per non-empty category, separated by "; "; empty if nothing to report.
    std::string summary() const;
};

/// Fills `out_of_bounds`, `out_of_bounds_per_feature` and `unknown_category` of
/// `report` (and `n_samples`); `unmatched` is filled by the mixing model. Values
/// within `tolerance` (fraction of the feature range, plus floating-point noise)
/// of the input space do not count as outside.
void check_inputs(const Matrix& X, const Bounds& input_space, const FeatureSchema* schema, PredictionReport& report,
                  double tolerance = 0.0);

/// Converts a per-row 0/1 mask into ascending row indices.
std::vector<uint32_t> rows_of(const std::vector<uint8_t>& mask);

class Rule;
struct MixingModel;

/// Prediction path shared by SupRB::predict and json::LoadedModel::predict:
/// applies `policy`, mixes `rules`, fills `report` (if given) and, with
/// `print_warnings`, writes its summary to stderr. Classification
/// (mixing.task): returns the class codes and, if `proba` is given, stores the
/// class probabilities there.
Vector predict_with_report(const MixingModel& mixing, const std::vector<const Rule*>& rules, const Matrix& X,
                           const Bounds& input_space, const FeatureSchema* schema, const BoundsPolicy& policy,
                           PredictionReport* report, bool print_warnings, Matrix* proba = nullptr);

}  // namespace suprb
