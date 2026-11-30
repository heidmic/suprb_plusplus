#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "suprb/prediction.hpp"
#include "suprb/solution.hpp"

namespace suprb {

namespace {
void describe(std::ostringstream& os, size_t count, size_t n, const char* what) {
    if (count == 0) return;
    char share[32];
    std::snprintf(share, sizeof share, "%.1f%%", n ? 100.0 * static_cast<double>(count) / static_cast<double>(n) : 0.0);
    if (os.tellp() > 0) os << "; ";
    os << count << " of " << n << " samples (" << share << ") " << what;
}
}  // namespace

std::string PredictionReport::summary() const {
    std::ostringstream os;
    describe(os, out_of_bounds.size(), n_samples, "are outside the training input space (beyond the tolerance)");
    describe(os, unknown_category.size(), n_samples, "have an unknown category");
    describe(os, unmatched.size(), n_samples, "are not matched by any rule and use the default rule");
    return os.str();
}

void BoundsPolicy::validate() const {
    if (!(tolerance >= 0.0) || !std::isfinite(tolerance))
        throw std::invalid_argument("oob_tolerance must be a finite number >= 0");
}

namespace {
/// Acceptance interval [lo, hi] of one numeric feature: the input space widened by the tolerance.
struct Limit {
    size_t j;
    double lo, hi;          // input space
    double lo_tol, hi_tol;  // widened by tolerance * range + floating-point noise
};

std::vector<Limit> limits(size_t cols, const Bounds& space, const FeatureSchema* schema, double tolerance) {
    std::vector<Limit> out;
    if (space.dims() == 0) return out;  // e.g. a hand-written JSON model: no bounds check
    if (space.dims() != cols)
        throw std::invalid_argument("check_inputs: input space has " + std::to_string(space.dims()) +
                                    " dimensions, X has " + std::to_string(cols) + " features");
    for (size_t j = 0; j < cols; ++j) {
        if (schema && schema->position[j] >= 0) continue;  // categorical
        const double lo = space.lower[j], hi = space.upper[j];
        const double noise = 16.0 * std::numeric_limits<double>::epsilon() *
                             std::max({1.0, std::abs(lo), std::abs(hi)});
        const double tol = tolerance * (hi - lo) + noise;
        out.push_back({j, lo, hi, lo - tol, hi + tol});
    }
    return out;
}
}  // namespace

void check_inputs(const Matrix& X, const Bounds& input_space, const FeatureSchema* schema, PredictionReport& report,
                  double tolerance) {
    const auto lim = limits(X.cols, input_space, schema, tolerance);
    report.n_samples = X.rows;
    report.out_of_bounds.clear();
    report.unknown_category.clear();
    report.out_of_bounds_per_feature.assign(X.cols, 0);

    for (size_t i = 0; i < X.rows; ++i) {
        const double* x = X.row(i);
        bool oob = false;
        for (const Limit& l : lim) {
            // NaN counts as outside: it can never be matched.
            if (!(l.lo_tol <= x[l.j] && x[l.j] <= l.hi_tol)) {
                ++report.out_of_bounds_per_feature[l.j];
                oob = true;
            }
        }
        if (oob) report.out_of_bounds.push_back(static_cast<uint32_t>(i));
        if (schema) {
            for (size_t p = 0; p < schema->n_categorical(); ++p) {
                if (schema->code(p, x[schema->categorical[p]]) < 0) {
                    report.unknown_category.push_back(static_cast<uint32_t>(i));
                    break;
                }
            }
        }
    }
}

std::vector<uint32_t> rows_of(const std::vector<uint8_t>& mask) {
    std::vector<uint32_t> rows;
    for (size_t i = 0; i < mask.size(); ++i)
        if (mask[i]) rows.push_back(static_cast<uint32_t>(i));
    return rows;
}

Vector predict_with_report(const MixingModel& mixing, const std::vector<const Rule*>& rules, const Matrix& X,
                           const Bounds& input_space, const FeatureSchema* schema, const BoundsPolicy& policy,
                           PredictionReport* report, bool print_warnings, Matrix* proba) {
    policy.validate();
    PredictionReport local;
    PredictionReport& r = report ? *report : local;
    check_inputs(X, input_space, schema, r, policy.tolerance);

    // Samples outside [lo, hi]: within the tolerance (or with clamp / extrapolate)
    // they are matched clamped (`Xm`); only `Clamp` also evaluates them clamped
    // (`Xe`). Beyond the tolerance with `Default` they skip matching.
    std::vector<uint8_t> far(X.rows, 0), skip;
    for (uint32_t i : r.out_of_bounds) far[i] = 1;
    Matrix Xm, Xe;
    bool use_m = false, use_e = false;
    const auto lim = limits(X.cols, input_space, schema, policy.tolerance);
    for (size_t i = 0; i < X.rows; ++i) {
        if (far[i] && policy.mode == OutOfBounds::Default) {
            if (skip.empty()) skip.assign(X.rows, 0);
            skip[i] = 1;
            continue;
        }
        const bool clamp_eval = far[i] && policy.mode == OutOfBounds::Clamp;
        for (const Limit& l : lim) {
            const double v = X(i, l.j);
            if (!(v < l.lo || v > l.hi)) continue;  // inside (or NaN: stays unmatched)
            const double c = v < l.lo ? l.lo : l.hi;
            if (!use_m) Xm = X, use_m = true;
            Xm(i, l.j) = c;
            if (clamp_eval) {
                if (!use_e) Xe = X, use_e = true;
                Xe(i, l.j) = c;
            }
        }
    }

    std::vector<uint8_t> matched;
    MixingOptions options;
    options.matched = &matched;
    if (use_m) options.match = &Xm;
    if (!skip.empty()) options.use_default = &skip;
    const Matrix& Xeval = use_e ? Xe : X;
    Vector pred;
    if (mixing.task.is_classification()) {
        Matrix P = mixing.predict_proba(Xeval, rules, /*cache=*/false, options);
        pred = argmax_rows(P);
        if (proba) *proba = std::move(P);
    } else {
        if (proba) throw std::logic_error("predict_proba: the model is not a classifier");
        pred = mixing(Xeval, rules, /*cache=*/false, options);
    }
    for (uint8_t& m : matched) m = !m;
    r.unmatched = rows_of(matched);
    if (print_warnings && !r.empty()) std::cerr << "SupRB: warning: " << r.summary() << std::endl;
    return pred;
}

}  // namespace suprb
