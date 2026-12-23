// SupRB C++ — interval rules (OrderedBound matching + ridge local model),
// optionally with category sets for categorical features (see features.hpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "suprb/features.hpp"
#include "suprb/json.hpp"
#include "suprb/matrix.hpp"
#include "suprb/portable_math.hpp"
#include "suprb/ridge.hpp"
#include "suprb/task.hpp"

namespace suprb {

class Rule;

// ---------------------------------------------------------------- fitness helpers
/// PACC = exp(-beta * error), maps an error to (0, 1].
inline double pseudo_accuracy(double error, double beta = 2.0) { return pmath::exp(-beta * error); }
/// Weighted sum (Emary et al. 2016).
inline double emary(double alpha, double x1, double x2) { return alpha * x1 + (1.0 - alpha) * x2; }
/// F-measure-like combination (Wu et al. 2018); larger alpha -> more weight on x2.
inline double wu(double alpha, double x1, double x2) {
    return ((1.0 + alpha * alpha) * x1 * x2) / (alpha * alpha * x1 + x2);
}

// ---------------------------------------------------------------- rule fitness
struct RuleFitness : Component {
    virtual double operator()(const Rule& rule) const = 0;
};

/// fitness = PACC(error) * 100
struct PseudoAccuracy : RuleFitness {
    double operator()(const Rule& rule) const override;
    std::string class_name() const override { return "suprb.rule.fitness.PseudoAccuracy"; }
};

/// Combines PACC (beta = 2) and the share of the input space volume covered by the rule.
struct VolumeRuleFitness : RuleFitness {
    explicit VolumeRuleFitness(double alpha) : alpha(alpha) {}
    double operator()(const Rule& rule) const override;
    void write_params(Config& cfg, const std::string& prefix) const override { cfg.add(prefix + "alpha", alpha); }
    virtual double combine(double x1, double x2) const = 0;
    double alpha;
};

struct VolumeEmary : VolumeRuleFitness {
    explicit VolumeEmary(double alpha = 0.99) : VolumeRuleFitness(alpha) {}
    double combine(double x1, double x2) const override { return emary(alpha, x1, x2); }
    std::string class_name() const override { return "suprb.rule.fitness.VolumeEmary"; }
};

/// Default rule fitness of SupRB.
struct VolumeWu : VolumeRuleFitness {
    explicit VolumeWu(double alpha = 0.05) : VolumeRuleFitness(alpha) {}
    double combine(double x1, double x2) const override {
        // Continuous extension for zero share and underflowed accuracy.
        if (x2 == 0.0) return alpha == 0.0 ? x1 : 0.0;
        return wu(alpha, x1, x2);
    }
    std::string class_name() const override { return "suprb.rule.fitness.VolumeWu"; }
};

// ---------------------------------------------------------------- rule
/// A rule matches the box [lower_i, upper_i] (OrderedBound, lower <= upper) and
/// predicts with a ridge model fitted on the matched training examples.
///
/// With a feature schema (`schema != nullptr`), categorical columns are matched by
/// `categories[p]` instead of their bounds (which are then fixed to [0, k-1] and
/// ignored). The local model is fitted on the numeric columns plus a one-hot
/// encoding of the categories the rule admits; `model.coef` keeps one entry per
/// column (0 for categorical columns) and `category_coef[p][c]` holds the one-hot
/// coefficient of category c (0 for categories outside the mask).
///
/// Classification rules (`n_classes > 0`) predict the class frequencies of
/// their match set (`proba`) instead; `model` stays unfitted and `error` is the
/// Brier score of `proba` on the match set (see task.hpp).
class Rule {
public:
    Rule() = default;
    Rule(Bounds bounds, std::shared_ptr<const Bounds> input_space, Ridge model,
         std::shared_ptr<const RuleFitness> fitness)
        : bounds(std::move(bounds)), input_space(std::move(input_space)), model(std::move(model)),
          fitness_fn(std::move(fitness)) {}

    bool matches(const double* x) const {
        if (!schema) {
            for (size_t i = 0; i < bounds.dims(); ++i)
                if (!in_interval(i, x[i])) return false;
            return true;
        }
        for (size_t i : schema->numeric)
            if (!in_interval(i, x[i])) return false;
        for (size_t p = 0; p < categories.size(); ++p)
            if (!admits(p, schema->code(p, x[schema->categorical[p]]))) return false;
        return true;
    }

    /// Match the data, fit the local model and evaluate error/fitness/experience.
    /// Classification: y holds class codes 0..n_classes-1.
    /// If the match set is identical to the one of the last fit, the local model
    /// (and therefore its predictions and error) is reused; fitness is always
    /// recomputed because it depends on the (possibly changed) volume.
    Rule& fit(const Matrix& X, const Vector& y);

    /// Numeric support volume times the admitted fraction of each category mask.
    double volume() const {
        if (!input_space) return with_categories(schema ? schema->numeric_volume(bounds) : bounds.volume());
        return with_categories(support_volume(bounds, *input_space, schema.get()));
    }
    /// Divide per axis only when products lose range. Preserve the original
    /// arithmetic (including rounding) for ordinary training spaces.
    double volume_share() const {
        if (!input_space) throw std::logic_error("volume_share: rule has no input space");
        const double total = space_volume(), part = volume();
        if (std::isnormal(total) && std::isnormal(part)) return part / total;
        return with_categories(support_volume(bounds, *input_space, schema.get(), true));
    }
    /// Volume of the input space this rule's volume is normalised by.
    double space_volume() const { return suprb::space_volume(*input_space, schema.get()); }

    /// Number of free parameters of the local model (at least 1).
    /// Regression: one coefficient per numeric feature, plus one per admitted
    /// category beyond the first of every categorical feature (the one-hot block
    /// of the admitted categories is collinear with the intercept), plus the
    /// intercept. Classification: n_classes - 1 free class frequencies.
    size_t n_model_params() const {
        if (n_classes > 0) return std::max<size_t>(1, n_classes - 1);
        size_t n = model.fit_intercept ? 1 : 0;
        if (!schema) return std::max<size_t>(1, n + bounds.dims());
        n += schema->numeric.size();
        for (const auto& m : categories) n += m.count() > 0 ? m.count() - 1 : 0;
        return std::max<size_t>(1, n);
    }

    double predict_row(const double* x) const {
        if (!schema) return model.predict_row(x);
        double p = model.intercept;
        for (size_t j : schema->numeric) p += model.coef[j] * x[j];
        for (size_t q = 0; q < category_coef.size(); ++q) {
            const int64_t c = schema->code(q, x[schema->categorical[q]]);
            if (c >= 0) p += category_coef[q][static_cast<size_t>(c)];  // unknown: all one-hot columns 0
        }
        return p;
    }

    std::shared_ptr<Rule> clone() const { return std::make_shared<Rule>(*this); }

    // ---- OrderedBound operations
    /// Enforce lower <= upper per dimension.
    void sort_bounds();
    /// Clip to the given box (constraint `Clip`).
    void clip(const Bounds& box);
    /// Widen dimensions narrower than `min_range` by min_range/2 on each side.
    void min_range(double min_range);

    /// Hamming distance of the match sets (fraction of differing examples).
    double hamming(const Rule& other) const;

    /// Attach a schema and initialise every category mask to {category of x} (x = origin).
    void init_categories(const SchemaPtr& s, const double* x);

    // ---- genotype / components
    Bounds bounds;
    std::shared_ptr<const Bounds> input_space;
    Ridge model;
    std::shared_ptr<const RuleFitness> fitness_fn;
    SchemaPtr schema;                       // null: all features numeric
    std::vector<CategoryMask> categories;   // one per categorical feature (schema order)
    uint32_t n_classes = 0;                 // > 0: classification rule (set by RuleInit)

    // ---- fitted state
    bool is_fitted = false;
    double error = std::numeric_limits<double>::infinity();
    double fitness = -std::numeric_limits<double>::infinity();
    double experience = 0.0;
    std::vector<uint32_t> match_idx;   // indices of matched training samples
    std::vector<uint64_t> match_bits;  // same, as bitset (for fast Hamming distances)
    size_t n_samples = 0;              // size of the training set the match set refers to
    Vector pred;                       // predictions on X[match_idx] (regression only)
    Vector proba;                      // classification: class frequencies of the match set
    std::vector<Vector> category_coef; // one-hot coefficients per categorical feature (size k)

    // ---- transient (novelty search)
    double novelty_score = 0.0;

private:
    /// Closed interval test of dimension i (false for NaN).
    double with_categories(double v) const {
        if (schema)
            for (const auto& m : categories) v *= static_cast<double>(m.count()) / static_cast<double>(m.k);
        return v;
    }
    bool in_interval(size_t i, double v) const { return bounds.lower[i] <= v && v <= bounds.upper[i]; }
    /// Does the mask of categorical feature p admit category `code` (-1: unknown)?
    bool admits(size_t p, int64_t code) const {
        if (code >= 0) return categories[p].test(static_cast<uint32_t>(code));
        return schema->unknown == UnknownCategory::DontCare && categories[p].all();
    }
    void fit_mixed_model(const Matrix& X, const Vector& y);
    void fit_class_frequencies(const Vector& y);
    bool model_valid_ = false;
};

using RulePtr = std::shared_ptr<Rule>;
using Pool = std::vector<RulePtr>;

// ---------------------------------------------------------------- default rule
/// Prediction for samples that no selected rule matches (SupRB::default_rule).
enum class DefaultRule {
    Zero,    // 0, as the Python reference (= the training mean for a standardised target);
             // classification: uniform class probabilities
    Mean,    // mean of the training target; classification: training class frequencies
    Linear,  // ridge model fitted on all training samples (regression only)
};

inline std::string to_string(DefaultRule d) {
    switch (d) {
        case DefaultRule::Mean: return "mean";
        case DefaultRule::Linear: return "linear";
        default: return "zero";
    }
}
inline DefaultRule default_rule_from_string(const std::string& s) {
    if (s == "zero") return DefaultRule::Zero;
    if (s == "mean") return DefaultRule::Mean;
    if (s == "linear") return DefaultRule::Linear;
    throw std::invalid_argument("default_rule must be 'zero', 'mean' or 'linear', got '" + s + "'");
}

/// The default rule fitted on all of (X, y): it covers the bounding box of X
/// (every category, if `schema` is set), its match set is all samples and its
/// local model is constant (Zero, Mean) or ridge with `alpha` (Linear). It is
/// never matched like a pool rule; the mixing model evaluates it where no
/// selected rule matches. With `n_classes > 0` it is a classification rule
/// (Linear is then an std::invalid_argument).
RulePtr make_default_rule(DefaultRule kind, const Matrix& X, const Vector& y, const SchemaPtr& schema,
                          std::shared_ptr<const Bounds> input_space, double alpha, uint32_t n_classes = 0);

}  // namespace suprb
