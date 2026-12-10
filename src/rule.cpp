#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "suprb/bits.hpp"
#include "suprb/rule.hpp"

namespace suprb {

double PseudoAccuracy::operator()(const Rule& rule) const { return pseudo_accuracy(rule.error) * 100.0; }

double VolumeRuleFitness::operator()(const Rule& rule) const {
    if (!rule.input_space) throw std::logic_error("VolumeRuleFitness: rule has no input space");
    const double volume_share = rule.volume() / rule.space_volume();
    return combine(pseudo_accuracy(rule.error, 2.0), volume_share) * 100.0;
}

void Rule::compute_match(const Matrix& X, std::vector<uint32_t>& idx, std::vector<uint64_t>& bits) {
    if (X.cols != bounds.dims()) throw std::invalid_argument("Rule::fit: dimension mismatch");
    if (schema) {
        if (categories.size() != schema->n_categorical())
            throw std::logic_error("Rule::fit: category masks do not match the feature schema");
        // Bounds of categorical columns carry no meaning; keep them canonical
        // (numeric mutation / constraint operators move them).
        for (size_t p = 0; p < categories.size(); ++p) {
            bounds.lower[schema->categorical[p]] = 0.0;
            bounds.upper[schema->categorical[p]] = static_cast<double>(schema->cardinality[p] - 1);
        }
    }

    // Match set, both as index list (for fitting) and as bitset (for the
    // cache check and for Rule::hamming in novelty search).
    idx.clear();
    idx.reserve(X.rows / 4 + 1);
    bits.assign((X.rows + 63) / 64, 0);
    for (size_t i = 0; i < X.rows; ++i) {
        if (!matches(X.row(i))) continue;
        idx.push_back(static_cast<uint32_t>(i));
        bits[i >> 6] |= uint64_t{1} << (i & 63);
    }
}

void Rule::set_unmatched(std::vector<uint64_t> bits, size_t n_rows) {
    is_fitted = false;
    error = std::numeric_limits<double>::infinity();
    fitness = -std::numeric_limits<double>::infinity();
    experience = 0.0;
    pred.clear();
    proba.clear();
    match_idx.clear();
    match_bits = std::move(bits);
    n_samples = n_rows;
    model_valid_ = false;
}

Rule& Rule::match(const Matrix& X) {
    last_fit_new_model_ = false;  // a copy inherits the flag of its parent
    std::vector<uint32_t> idx;
    std::vector<uint64_t> bits;
    compute_match(X, idx, bits);
    if (idx.empty()) {
        set_unmatched(std::move(bits), X.rows);
        return *this;
    }
    if (model_valid_ && n_samples == X.rows && match_bits == bits) {
        // Same match set: the model stays valid (fit() would reuse it).
        is_fitted = true;
        fitness = (*fitness_fn)(*this);
        return *this;
    }
    match_idx = std::move(idx);
    match_bits = std::move(bits);
    n_samples = X.rows;
    experience = static_cast<double>(match_idx.size());
    // The model (inherited from a parent or of an older genotype) does not belong
    // to this match set any more.
    model_valid_ = false;
    is_fitted = false;
    error = std::numeric_limits<double>::infinity();
    fitness = -std::numeric_limits<double>::infinity();
    pred.clear();
    proba.clear();
    return *this;
}

Rule& Rule::fit(const Matrix& X, const Vector& y) {
    match(X);  // resets last_fit_new_model_
    if (match_idx.empty()) return *this;  // no match: unfitted
    if (model_valid_) return *this;       // same match set as the last model: reused, fitness recomputed

    if (n_classes) {
        fit_class_frequencies(y);
    } else {
        if (schema) fit_mixed_model(X, y);
        else model.fit(X, y, match_idx);
        pred.resize(match_idx.size());
        double se = 0.0;
        for (size_t k = 0; k < match_idx.size(); ++k) {
            pred[k] = predict_row(X.row(match_idx[k]));
            const double d = y[match_idx[k]] - pred[k];
            se += d * d;
        }
        error = std::max(se / static_cast<double>(match_idx.size()), 1e-4);
    }
    is_fitted = true;
    model_valid_ = true;
    last_fit_new_model_ = true;
    fitness = (*fitness_fn)(*this);
    return *this;
}

void Rule::fit_class_frequencies(const Vector& y) {
    proba.assign(n_classes, 0.0);
    for (uint32_t i : match_idx) {
        const double c = y[i];
        if (!(c >= 0.0 && c < static_cast<double>(n_classes)))
            throw std::invalid_argument("Rule::fit: class code out of range");
        proba[static_cast<size_t>(c)] += 1.0;
    }
    double sum_sq = 0.0;
    for (double& p : proba) {
        p /= static_cast<double>(match_idx.size());
        sum_sq += p * p;
    }
    // Brier score of the frequencies on their own match set: 1 - sum_k p_k^2.
    // Same floor as the MSE of regression rules (it is used as 1 / error in mixing).
    error = std::max(1.0 - sum_sq, 1e-4);
    pred.clear();
}

void Rule::fit_mixed_model(const Matrix& X, const Vector& y) {
    // Design matrix of the matched samples: numeric columns, then one one-hot
    // column per admitted category (in schema / category order).
    const auto& S = *schema;
    std::vector<std::vector<uint32_t>> admitted(categories.size());
    size_t width = S.numeric.size();
    for (size_t p = 0; p < categories.size(); ++p) {
        admitted[p] = categories[p].members();
        width += admitted[p].size();
    }
    std::vector<std::vector<int64_t>> column(categories.size());  // category -> design column (-1: not admitted)
    size_t col = S.numeric.size();
    for (size_t p = 0; p < categories.size(); ++p) {
        column[p].assign(S.cardinality[p], -1);
        for (uint32_t c : admitted[p]) column[p][c] = static_cast<int64_t>(col++);
    }

    // Unknown or non-admitted categories leave their one-hot block all zero.
    Matrix Z(match_idx.size(), width, 0.0);
    Vector yz(match_idx.size());
    for (size_t r = 0; r < match_idx.size(); ++r) {
        const double* x = X.row(match_idx[r]);
        yz[r] = y[match_idx[r]];
        double* z = Z.row(r);
        for (size_t q = 0; q < S.numeric.size(); ++q) z[q] = x[S.numeric[q]];
        for (size_t p = 0; p < categories.size(); ++p) {
            const int64_t c = S.code(p, x[S.categorical[p]]);
            if (c >= 0 && column[p][static_cast<size_t>(c)] >= 0) z[column[p][static_cast<size_t>(c)]] = 1.0;
        }
    }
    std::vector<uint32_t> all(match_idx.size());  // Z holds only matched rows: fit on all of them
    std::iota(all.begin(), all.end(), 0u);

    Ridge design(model.alpha, model.fit_intercept);
    design.fit(Z, yz, all);

    // Back to the per-column layout used for prediction and export.
    model.intercept = design.intercept;
    model.coef.assign(X.cols, 0.0);
    for (size_t q = 0; q < S.numeric.size(); ++q) model.coef[S.numeric[q]] = design.coef[q];
    category_coef.assign(categories.size(), Vector{});
    for (size_t p = 0; p < categories.size(); ++p) {
        category_coef[p].assign(S.cardinality[p], 0.0);
        for (uint32_t c : admitted[p]) category_coef[p][c] = design.coef[static_cast<size_t>(column[p][c])];
    }
}

void Rule::init_categories(const SchemaPtr& s, const double* x) {
    schema = s;
    categories.clear();
    if (!s) return;
    for (size_t p = 0; p < s->n_categorical(); ++p) {
        CategoryMask m(s->cardinality[p]);
        m.set(s->origin_code(p, x[s->categorical[p]]));
        categories.push_back(std::move(m));
    }
}

void Rule::sort_bounds() {
    for (size_t i = 0; i < bounds.dims(); ++i)
        if (bounds.lower[i] > bounds.upper[i]) std::swap(bounds.lower[i], bounds.upper[i]);
}

void Rule::clip(const Bounds& box) {
    for (size_t i = 0; i < bounds.dims(); ++i) {
        bounds.lower[i] = std::clamp(bounds.lower[i], box.lower[i], box.upper[i]);
        bounds.upper[i] = std::clamp(bounds.upper[i], box.lower[i], box.upper[i]);
    }
}

void Rule::min_range(double mr) {
    if (!(mr > 0)) return;
    for (size_t i = 0; i < bounds.dims(); ++i) {
        if (bounds.upper[i] - bounds.lower[i] < mr) {
            bounds.lower[i] -= mr / 2;
            bounds.upper[i] += mr / 2;
        }
    }
}

RulePtr make_default_rule(DefaultRule kind, const Matrix& X, const Vector& y, const SchemaPtr& schema,
                          std::shared_ptr<const Bounds> input_space, double alpha, uint32_t n_classes) {
    if (X.rows == 0 || X.rows != y.size()) throw std::invalid_argument("make_default_rule: bad training data");
    if (n_classes && kind == DefaultRule::Linear)
        throw std::invalid_argument("default_rule 'linear' is not available for classification; use 'mean' or 'zero'");
    auto r = std::make_shared<Rule>(estimate_bounds(X), std::move(input_space), Ridge(alpha),
                                    std::make_shared<PseudoAccuracy>());
    if (schema) {
        r->schema = schema;
        for (uint32_t k : schema->cardinality) r->categories.emplace_back(k, /*all=*/true);
    }
    r->n_classes = n_classes;
    if (kind == DefaultRule::Linear || (n_classes && kind == DefaultRule::Mean)) {
        r->fit(X, y);  // the bounding box (and all categories) match every training sample
        if (r->match_idx.size() != X.rows) throw std::logic_error("make_default_rule: not all samples matched");
        return r;
    }

    double c = 0.0;
    if (kind == DefaultRule::Mean) {
        for (double v : y) c += v;
        c /= static_cast<double>(y.size());
    }
    if (!n_classes) {
        r->model.coef.assign(X.cols, 0.0);
        r->model.intercept = c;
        if (schema)
            for (uint32_t k : schema->cardinality) r->category_coef.emplace_back(k, 0.0);
    }
    r->n_samples = X.rows;
    r->match_idx.resize(X.rows);
    std::iota(r->match_idx.begin(), r->match_idx.end(), 0u);
    r->match_bits.assign((X.rows + 63) / 64, ~uint64_t{0});
    if (X.rows % 64) r->match_bits.back() = (uint64_t{1} << (X.rows % 64)) - 1;
    r->experience = static_cast<double>(X.rows);
    if (n_classes) {
        // Zero: uniform probabilities, Brier score 1 - 1/k for any y.
        r->proba.assign(n_classes, 1.0 / static_cast<double>(n_classes));
        r->error = 1.0 - 1.0 / static_cast<double>(n_classes);
        r->is_fitted = true;
        r->fitness = (*r->fitness_fn)(*r);
        return r;
    }
    r->pred.assign(X.rows, c);
    double se = 0.0;
    for (double v : y) se += (v - c) * (v - c);
    r->error = std::max(se / static_cast<double>(X.rows), 1e-4);
    r->is_fitted = true;
    r->fitness = (*r->fitness_fn)(*r);
    return r;
}

double Rule::hamming(const Rule& other) const {
    if (n_samples != other.n_samples || n_samples == 0)
        throw std::logic_error("Rule::hamming: rules were fitted on different data");
    size_t diff = 0;
    for (size_t w = 0; w < match_bits.size(); ++w) diff += popcount64(match_bits[w] ^ other.match_bits[w]);
    return static_cast<double>(diff) / static_cast<double>(n_samples);
}

}  // namespace suprb
