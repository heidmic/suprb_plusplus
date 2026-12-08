#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "parallel.hpp"
#include "suprb/rule_discovery.hpp"

namespace suprb::rd {

namespace {
const char* kNone = "NoneType";

Matrix rows_of(const Matrix& X, const std::vector<size_t>& idx) {
    Matrix out(idx.size(), X.cols);
    for (size_t k = 0; k < idx.size(); ++k) std::copy(X.row(idx[k]), X.row(idx[k]) + X.cols, out.row(k));
    return out;
}

std::vector<Vector> to_vectors(const Matrix& M) {
    std::vector<Vector> out(M.rows);
    for (size_t i = 0; i < M.rows; ++i) out[i].assign(M.row(i), M.row(i) + M.cols);
    return out;
}

/// The rules at the given (possibly repeated) indices.
std::vector<RulePtr> pick(const std::vector<RulePtr>& rules, const std::vector<size_t>& idx) {
    std::vector<RulePtr> out;
    out.reserve(idx.size());
    for (size_t i : idx) out.push_back(rules[i]);
    return out;
}

void write_ndarray_or_none(Config& cfg, const std::string& key, const std::shared_ptr<const Bounds>& b, bool auto_b) {
    // Auto-estimated bounds are fitted state in Python (the parameter stays None).
    cfg.add(key, (!b || auto_b) ? JsonValue(kNone) : JsonValue("class:numpy.ndarray"));
}
}  // namespace

// ================================================================ origin generation
std::vector<Vector> UniformInputOrigin::operator()(size_t n_rules, const Matrix& X, const Vector&, const Pool&,
                                                   const Solution*, Rng& rng) const {
    const Bounds b = estimate_bounds(X);
    std::vector<Vector> out(n_rules, Vector(X.cols));
    for (auto& o : out)
        for (size_t j = 0; j < X.cols; ++j) o[j] = rng.uniform(b.lower[j], b.upper[j]);
    return out;
}

std::vector<Vector> UniformSamplesOrigin::operator()(size_t n_rules, const Matrix& X, const Vector&, const Pool&,
                                                     const Solution*, Rng& rng) const {
    return to_vectors(rows_of(X, rng.choice(X.rows, n_rules)));
}

std::vector<Vector> RouletteWheelOrigin::operator()(size_t n_rules, const Matrix& X, const Vector& y,
                                                    const Pool& pool, const Solution* elitist, Rng& rng) const {
    std::vector<const Rule*> subgroup;
    if (elitist && use_elitist) {
        subgroup = elitist->subpopulation();
    } else {
        for (const auto& r : pool) subgroup.push_back(r.get());
    }
    // Sample origins proportionally to the weights; uniformly if there is no
    // elitist yet or all weights are zero.
    std::vector<size_t> idx;
    if (!subgroup.empty() && elitist) {
        const Vector w = weights(subgroup, X, y, *elitist);
        const double sum = std::accumulate(w.begin(), w.end(), 0.0);
        idx = sum != 0.0 ? rng.weighted_choice(w, n_rules) : rng.choice(X.rows, n_rules);
    } else {
        idx = rng.choice(X.rows, n_rules);
    }
    return to_vectors(rows_of(X, idx));
}

Vector Matching::weights(const std::vector<const Rule*>& subgroup, const Matrix& X, const Vector&,
                         const Solution&) const {
    Vector w(X.rows, static_cast<double>(subgroup.size()));
    for (const Rule* r : subgroup)
        for (uint32_t i : r->match_idx) w[i] -= 1.0;  // count of rules NOT matching example i
    return w;
}

Vector SquaredError::weights(const std::vector<const Rule*>&, const Matrix& X, const Vector& y,
                             const Solution& elitist) const {
    Solution all_rules;
    const Solution* sol = &elitist;
    if (!use_elitist) {
        all_rules = elitist.with_genome(std::vector<uint8_t>(elitist.pool->size(), 1));
        sol = &all_rules;
    }
    Vector w(X.rows);
    if (sol->mixing->task.is_classification()) {
        // Per-sample Brier score of the mixed class probabilities.
        const Matrix P = sol->predict_proba(X, /*cache=*/true);
        for (size_t i = 0; i < X.rows; ++i) {
            double s = 0.0;
            for (size_t k = 0; k < P.cols; ++k) {
                const double d = P(i, k) - (static_cast<double>(k) == y[i] ? 1.0 : 0.0);
                s += d * d;
            }
            w[i] = s;
        }
        return w;
    }
    const Vector pred = sol->predict(X, /*cache=*/true);
    for (size_t i = 0; i < X.rows; ++i) w[i] = (pred[i] - y[i]) * (pred[i] - y[i]);
    return w;
}

// ================================================================ rule initialisation
RulePtr RuleInit::make_rule(Bounds b, std::vector<CategoryMask> categories) const {
    auto rule = std::make_shared<Rule>(std::move(b), bounds, Ridge(model.alpha, model.fit_intercept), fitness);
    rule->n_classes = n_classes;
    rule->schema = schema;
    rule->categories = std::move(categories);
    return rule;
}

RulePtr RuleInit::operator()(Rng& rng, const Vector* mean) const {
    if (!bounds) throw std::logic_error("RuleInit: bounds are not set");
    Vector m;
    if (mean) {
        m = *mean;
    } else {
        m.resize(bounds->dims());
        for (size_t j = 0; j < m.size(); ++j) m[j] = rng.uniform(bounds->lower[j], bounds->upper[j]);
    }
    // init_categories draws no random numbers, so the stream is the same as
    // sampling the bounds first (the order of the reference).
    auto rule = make_rule(Bounds(m.size()));
    if (schema) rule->init_categories(schema, m.data());
    sample_rule(*rule, m, rng);
    return rule;
}

void RuleInit::write_params(Config& cfg, const std::string& prefix) const {
    write_ndarray_or_none(cfg, prefix + "bounds", bounds, auto_bounds);
    write_component(cfg, prefix + "fitness", fitness.get());
    cfg.add(prefix + "matching_type", kNone);
    // sklearn.linear_model.Ridge parameters
    const std::string mp = prefix + "model__";
    cfg.add(mp + "alpha", model.alpha);
    cfg.add(mp + "copy_X", true);
    cfg.add(mp + "fit_intercept", model.fit_intercept);
    cfg.add(mp + "max_iter", kNone);
    cfg.add(mp + "positive", false);
    cfg.add(mp + "random_state", kNone);
    cfg.add(mp + "solver", "auto");
    cfg.add(mp + "tol", 0.0001);
    cfg.add(prefix + "model", "class:sklearn.linear_model._ridge.Ridge");
}

void MeanInit::sample_bounds(Bounds& b, const Vector& mean, Rng&) const {
    b.lower = mean;
    b.upper = mean;
}

// Note: the bound samplers / mutations below draw all lower bounds before all
// upper bounds (or alternate per dimension) exactly like the reference; merging
// the loops would change the random stream.
void NormalInit::sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const {
    for (size_t j = 0; j < mean.size(); ++j) b.lower[j] = rng.normal(mean[j], sigma);
    for (size_t j = 0; j < mean.size(); ++j) b.upper[j] = rng.normal(mean[j], sigma);
    for (size_t j = 0; j < mean.size(); ++j)
        if (b.lower[j] > b.upper[j]) std::swap(b.lower[j], b.upper[j]);
}

void NormalInit::write_params(Config& cfg, const std::string& prefix) const {
    RuleInit::write_params(cfg, prefix);
    cfg.add(prefix + "sigma", sigma);
}

void HalfnormInit::sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const {
    for (size_t j = 0; j < mean.size(); ++j) b.lower[j] = mean[j] - rng.halfnormal(sigma);
    for (size_t j = 0; j < mean.size(); ++j) b.upper[j] = mean[j] + rng.halfnormal(sigma);
}

void HalfnormInit::write_params(Config& cfg, const std::string& prefix) const {
    RuleInit::write_params(cfg, prefix);
    cfg.add(prefix + "sigma", sigma);
}

// ---------------------------------------------------------------- uninformed samplers (random search)
namespace {

/// Interval of the given width containing `o`: [o - u * width, o + (1 - u) * width]
/// (u ~ U(0, 1) places it uniformly among all positions containing `o`),
/// and shifted back into [lo, hi] if it reaches beyond (width and origin kept;
/// an origin outside [lo, hi] is treated as lying on the nearest border).
void place_interval(double& lower, double& upper, double o, double width, double lo, double hi, double u) {
    o = std::clamp(o, lo, hi);
    width = std::clamp(width, 0.0, hi - lo);
    lower = o - u * width;
    upper = lower + width;
    if (lower < lo) {
        lower = lo;
        upper = lo + width;
    } else if (upper > hi) {
        upper = hi;
        lower = hi - width;
    }
    // Rounding must never exclude the origin.
    lower = std::min(lower, o);
    upper = std::max(upper, o);
}

/// Admit the origin's category plus m - 1 uniformly drawn others, m = stochastic
/// rounding of share * k (at least 1, at most k).
void sample_categories(CategoryMask& mask, uint32_t origin, double share, Rng& rng) {
    const uint32_t k = mask.k;
    const double x = std::clamp(share, 0.0, 1.0) * static_cast<double>(k);
    const double fl = std::floor(x);
    const bool up = rng.random() < x - fl;  // always drawn: the stream does not depend on x
    const auto m = static_cast<uint32_t>(std::clamp(fl + (up ? 1.0 : 0.0), 1.0, static_cast<double>(k)));
    mask = CategoryMask(k);
    mask.set(origin);
    if (m > 1)
        for (size_t c : rng.choice_without_replacement(k - 1, m - 1))
            mask.set(static_cast<uint32_t>(c) + (c >= origin ? 1u : 0u));
}

/// TargetVolumeInit; `schema` null: all features numeric.
void sample_target_volume(Bounds& b, std::vector<CategoryMask>* categories, const FeatureSchema* schema,
                          const Bounds& space, const Vector& mean, Rng& rng) {
    const size_t d = mean.size();
    const double log_c = pmath::log(1.0 - rng.random());  // c ~ U(0, 1]
    // Dirichlet(1, ..., 1) = normalised Exp(1) variables.
    Vector e(d);
    double sum = 0.0;
    for (size_t j = 0; j < d; ++j) sum += (e[j] = -pmath::log(1.0 - rng.random()));
    for (size_t j = 0; j < d; ++j) {
        const double p = sum > 0.0 ? e[j] / sum : 1.0 / static_cast<double>(d);
        const double share = pmath::exp(p * log_c);  // c^p_j
        if (schema && schema->is_categorical(j)) {
            const auto q = static_cast<size_t>(schema->position[j]);
            sample_categories((*categories)[q], schema->origin_code(q, mean[j]), share, rng);
        } else {
            const double lo = space.lower[j], hi = space.upper[j];
            place_interval(b.lower[j], b.upper[j], mean[j], share * (hi - lo), lo, hi, rng.random());
        }
    }
}

/// UniformOffsetInit; `schema` null: all features numeric.
void sample_uniform_offset(Bounds& b, std::vector<CategoryMask>* categories, const FeatureSchema* schema,
                           const Bounds& space, const Vector& mean, Rng& rng) {
    for (size_t j = 0; j < mean.size(); ++j) {
        const double u1 = rng.random(), u2 = rng.random();
        if (schema && schema->is_categorical(j)) {
            const auto q = static_cast<size_t>(schema->position[j]);
            sample_categories((*categories)[q], schema->origin_code(q, mean[j]), 0.5 * (u1 + u2), rng);
        } else {
            const double lo = space.lower[j], hi = space.upper[j];
            // [o - u1 R/2, o + u2 R/2]: width (u1 + u2) R/2 with the share
            // u1 / (u1 + u2) of it below the origin.
            const double width = 0.5 * (u1 + u2) * (hi - lo);
            const double u = (u1 + u2) > 0.0 ? u1 / (u1 + u2) : 0.0;
            place_interval(b.lower[j], b.upper[j], mean[j], width, lo, hi, u);
        }
    }
}

void check_space(const std::shared_ptr<const Bounds>& space, const Vector& mean, const char* who) {
    if (!space) throw std::logic_error(std::string(who) + ": bounds are not set");
    if (space->dims() != mean.size()) throw std::invalid_argument(std::string(who) + ": origin dimension mismatch");
}

}  // namespace

void TargetVolumeInit::sample_rule(Rule& rule, const Vector& mean, Rng& rng) const {
    check_space(bounds, mean, "TargetVolumeInit");
    sample_target_volume(rule.bounds, &rule.categories, rule.schema.get(), *bounds, mean, rng);
}

void TargetVolumeInit::sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const {
    check_space(bounds, mean, "TargetVolumeInit");
    sample_target_volume(b, nullptr, nullptr, *bounds, mean, rng);
}

void UniformOffsetInit::sample_rule(Rule& rule, const Vector& mean, Rng& rng) const {
    check_space(bounds, mean, "UniformOffsetInit");
    sample_uniform_offset(rule.bounds, &rule.categories, rule.schema.get(), *bounds, mean, rng);
}

void UniformOffsetInit::sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const {
    check_space(bounds, mean, "UniformOffsetInit");
    sample_uniform_offset(b, nullptr, nullptr, *bounds, mean, rng);
}

// ================================================================ novelty-based final selection
std::vector<size_t> select_novel(const std::vector<const std::vector<uint64_t>*>& bits,
                                 const std::vector<double>& fitness, const Pool& pool, size_t n_samples,
                                 size_t n_select, int n_jobs) {
    if (bits.size() != fitness.size()) throw std::invalid_argument("select_novel: bits and fitness differ in length");
    if (bits.empty() || n_select == 0) return {};
    if (n_samples == 0) throw std::invalid_argument("select_novel: no training samples");
    const size_t words = (n_samples + 63) / 64;
    for (const auto* b : bits)
        if (!b || b->size() != words) throw std::logic_error("select_novel: match sets of different data");
    for (const auto& p : pool)
        if (p->n_samples != n_samples || p->match_bits.size() != words)
            throw std::logic_error("select_novel: pool rule was fitted on different data");

    // Fitness order (stable): std::max_element below returns the first maximum.
    std::vector<size_t> order(bits.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fitness[a] > fitness[b]; });

    // Same arithmetic as Rule::hamming.
    auto distance = [&](const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        size_t diff = 0;
        for (size_t w = 0; w < words; ++w) diff += popcount64(a[w] ^ b[w]);
        return static_cast<double>(diff) / static_cast<double>(n_samples);
    };

    // Blocks of candidates per task; every entry is written by exactly one task,
    // so the result does not depend on the number of threads.
    const size_t n = order.size();
    constexpr size_t block = 512;
    const size_t n_blocks = (n + block - 1) / block;
    auto for_blocks = [&](size_t work_per_item, auto&& f) {
        const int jobs = n * work_per_item >= (size_t{1} << 18) ? n_jobs : 1;
        detail::parallel_for(n_blocks, jobs, [&](size_t blk) {
            const size_t end = std::min(n, (blk + 1) * block);
            for (size_t i = blk * block; i < end; ++i) f(i);
        });
    };

    std::vector<double> nearest(n, std::numeric_limits<double>::infinity());
    for_blocks(pool.size() * words, [&](size_t i) {
        for (const auto& p : pool) nearest[i] = std::min(nearest[i], distance(*bits[order[i]], p->match_bits));
    });

    std::vector<size_t> chosen;
    const size_t limit = std::min(n_select, n);
    for (size_t slot = 0; slot < limit; ++slot) {
        const auto it = std::max_element(nearest.begin(), nearest.end());
        if (*it <= 0.0) break;
        const size_t j = static_cast<size_t>(it - nearest.begin());
        chosen.push_back(order[j]);
        const std::vector<uint64_t>& picked = *bits[order[j]];
        for_blocks(words, [&](size_t i) { nearest[i] = std::min(nearest[i], distance(*bits[order[i]], picked)); });
    }
    return chosen;
}

// ================================================================ mutation
void RuleMutation::write_params(Config& cfg, const std::string& prefix) const {
    cfg.add(prefix + "matching_type", kNone);
    cfg.add(prefix + "sigma", sigma);
}

void Normal::mutate(Rule& r, Rng& rng, double s) const {
    for (size_t j = 0; j < r.bounds.dims(); ++j) {
        r.bounds.lower[j] += rng.normal(0.0, s);
        r.bounds.upper[j] += rng.normal(0.0, s);
    }
    r.sort_bounds();
}

void Halfnorm::mutate(Rule& r, Rng& rng, double s) const {
    const size_t d = r.bounds.dims();
    Vector mean(d);
    for (size_t j = 0; j < d; ++j) mean[j] = 0.5 * (r.bounds.lower[j] + r.bounds.upper[j]);
    for (size_t j = 0; j < d; ++j) r.bounds.lower[j] = mean[j] - rng.halfnormal(s / 2);
    for (size_t j = 0; j < d; ++j) r.bounds.upper[j] = mean[j] + rng.halfnormal(s / 2);
    r.sort_bounds();
}

void HalfnormIncrease::mutate(Rule& r, Rng& rng, double s) const {
    const size_t d = r.bounds.dims();
    for (size_t j = 0; j < d; ++j) r.bounds.lower[j] -= rng.halfnormal(s / 2);
    for (size_t j = 0; j < d; ++j) r.bounds.upper[j] += rng.halfnormal(s / 2);
    r.sort_bounds();
}

void Uniform::mutate(Rule& r, Rng& rng, double s) const {
    for (size_t j = 0; j < r.bounds.dims(); ++j) {
        r.bounds.lower[j] += rng.uniform(-s, s);
        r.bounds.upper[j] += rng.uniform(-s, s);
    }
    r.sort_bounds();
}

void UniformIncrease::mutate(Rule& r, Rng& rng, double s) const {
    const size_t d = r.bounds.dims();
    for (size_t j = 0; j < d; ++j) r.bounds.lower[j] -= rng.uniform(0.0, s);
    for (size_t j = 0; j < d; ++j) r.bounds.upper[j] += rng.uniform(0.0, s);
    r.sort_bounds();
}

RulePtr SigmaRange::operator()(const Rule& rule, Rng& rng) const {
    const double s = rng.uniform(low, high);  // thread-safe: no shared state is modified
    auto child = rule.clone();
    mutation->mutate(*child, rng, s);
    mutate_categories(*child, rng);
    return child;
}

void SigmaRange::write_params(Config& cfg, const std::string& prefix) const {
    cfg.add(prefix + "high", high);
    cfg.add(prefix + "low", low);
    write_component(cfg, prefix + "mutation", mutation.get());
}

// ---------------------------------------------------------------- categorical mutation
// Each category is flipped (BitFlip) or added (Increase) with probability(k).
void CategoryBitFlip::mutate(Rule& r, Rng& rng) const {
    for (auto& m : r.categories) {
        const double p = probability(m.k);
        CategoryMask next = m;
        for (uint32_t c = 0; c < m.k; ++c)
            if (rng.random() < p) next.flip(c);
        if (!next.none()) m = std::move(next);  // never admit no category at all
    }
}

void CategoryIncrease::mutate(Rule& r, Rng& rng) const {
    for (auto& m : r.categories) {
        const double p = probability(m.k);
        for (uint32_t c = 0; c < m.k; ++c)
            if (!m.test(c) && rng.random() < p) m.set(c);
    }
}

// ================================================================ selection
std::vector<RulePtr> Fittest::operator()(const std::vector<RulePtr>& rules, Rng&, size_t size) const {
    std::vector<RulePtr> sorted = rules;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const RulePtr& a, const RulePtr& b) { return a->fitness > b->fitness; });
    if (sorted.size() > size) sorted.resize(size);
    return sorted;
}

std::vector<RulePtr> RouletteWheel::operator()(const std::vector<RulePtr>& rules, Rng& rng, size_t size) const {
    std::vector<RulePtr> valid;
    for (const auto& r : rules)
        if (r->fitness != -std::numeric_limits<double>::infinity()) valid.push_back(r);
    if (valid.empty()) {  // no rule has a finite fitness: fall back to uniform choice
        if (rules.empty()) return {};
        return pick(rules, rng.choice(rules.size(), size));
    }
    Vector w(valid.size());
    for (size_t i = 0; i < valid.size(); ++i) w[i] = std::max(0.0, valid[i]->fitness);
    return pick(valid, rng.weighted_choice(w, size));
}

std::vector<RulePtr> NondominatedSort::operator()(const std::vector<RulePtr>& rules, Rng& rng, size_t size) const {
    if (rules.empty()) return {};
    // Literal port of the reference implementation (including its removal-while-iterating semantics).
    std::vector<RulePtr> candidates{rules[0]};
    for (size_t r = 1; r < rules.size(); ++r) {
        const Rule& rule = *rules[r];
        bool to_be_added = false;
        size_t i = 0;
        while (i < candidates.size()) {
            const Rule& can = *candidates[i];
            if (can.error < rule.error && can.volume() > rule.volume()) {
                to_be_added = false;
                break;
            } else if (can.error > rule.error && can.volume() < rule.volume()) {
                candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(i));
                to_be_added = true;
            } else {
                to_be_added = true;
            }
            ++i;
        }
        if (to_be_added) candidates.push_back(rules[r]);
    }
    return pick(candidates, rng.choice(candidates.size(), size));
}

std::vector<RulePtr> Random::operator()(const std::vector<RulePtr>& rules, Rng& rng, size_t size) const {
    if (rules.empty()) return {};
    return pick(rules, rng.choice(rules.size(), size));
}

// ================================================================ acceptance
bool MaxError::operator()(const Rule& rule, const Matrix&, const Vector&) const { return rule.error <= max_error; }

bool Variance::operator()(const Rule& rule, const Matrix&, const Vector& y) const {
    if (rule.experience < 1 || rule.match_idx.empty()) return false;
    // Classification: the no-information model is the uniform distribution
    // (Brier score 1 - 1/k on any match set).
    if (rule.n_classes) return rule.error <= (1.0 - 1.0 / static_cast<double>(rule.n_classes)) / beta;
    double s = 0.0;
    for (uint32_t i : rule.match_idx) s += y[i] * y[i];
    const double default_error = s / (static_cast<double>(rule.match_idx.size()) * beta);
    return rule.error <= default_error;
}

void Variance::write_params(Config& cfg, const std::string& prefix) const { cfg.add(prefix + "beta", beta); }

// ================================================================ constraints
Rule& Clip::operator()(Rule& rule) const {
    if (!bounds) throw std::logic_error("Clip: bounds are not set");
    rule.clip(*bounds);
    return rule;
}

void Clip::write_params(Config& cfg, const std::string& prefix) const {
    write_ndarray_or_none(cfg, prefix + "bounds", bounds, auto_bounds);
}

void CombinedConstraint::write_params(Config& cfg, const std::string& prefix) const {
    write_component(cfg, prefix + "clip", clip.get());
    write_component(cfg, prefix + "min_range", min_range.get());
}

// ================================================================ crossover
void RuleCrossover::write_params(Config& cfg, const std::string& prefix) const {
    cfg.add(prefix + "crossover_rate", crossover_rate);
    cfg.add(prefix + "matching_type", kNone);
}

std::pair<RulePtr, RulePtr> UniformCrossover::execute(const Rule& A, const Rule& B, Rng& rng) const {
    auto a = A.clone();
    auto b = B.clone();
    for (size_t j = 0; j < A.bounds.dims(); ++j) {
        // Per dimension, the children swap their parents' interval (and, for a
        // categorical column, its category mask) with probability 1/2.
        const bool keep = rng.integers(2) == 1;
        if (!keep) {
            a->bounds.lower[j] = B.bounds.lower[j];
            a->bounds.upper[j] = B.bounds.upper[j];
            b->bounds.lower[j] = A.bounds.lower[j];
            b->bounds.upper[j] = A.bounds.upper[j];
            if (A.schema && A.schema->is_categorical(j)) {
                const auto p = static_cast<size_t>(A.schema->position[j]);
                a->categories[p] = B.categories[p];
                b->categories[p] = A.categories[p];
            }
        }
    }
    return {a, b};
}

// ================================================================ base optimizer
void RuleDiscovery::set_bounds_if_missing(const std::shared_ptr<const Bounds>& b) {
    if (init) adopt_estimated_bounds(init->bounds, init->auto_bounds, b, "rule initialization");
    if (constraint) constraint->set_bounds_if_missing(b);
}

void RuleDiscovery::set_schema(const SchemaPtr& schema, const std::shared_ptr<const CategoricalMutation>& categorical) {
    if (init) init->schema = schema;
    if (RuleMutation* m = rule_mutation()) {
        if (!schema) m->categorical = nullptr;
        else m->categorical = categorical ? categorical : m->default_categorical();
    }
}

void RuleDiscovery::write_common_params(Config& cfg, const std::string& prefix) const {
    write_component(cfg, prefix + "acceptance", acceptance.get());
    write_component(cfg, prefix + "constraint", constraint.get());
    write_component(cfg, prefix + "init", init.get());
    cfg.add(prefix + "n_iter", n_iter);
    cfg.add(prefix + "n_jobs", n_jobs);
    write_component(cfg, prefix + "origin_generation", origin_generation.get());
    cfg.add(prefix + "random_state", kNone);
}

std::vector<RulePtr> RuleDiscovery::filter_invalid_rules(const Matrix& X, const Vector& y,
                                                         const std::vector<RulePtr>& rules) const {
    std::vector<RulePtr> out;
    for (const auto& r : rules)
        if (r && (*acceptance)(*r, X, y)) out.push_back(r);
    return out;
}

std::vector<RulePtr> RuleDiscovery::initial_rules(const std::vector<Vector>& origins, const Matrix& X,
                                                  const Vector& y, Rng& rng, RdCounters* counters) const {
    std::vector<RulePtr> out;
    out.reserve(origins.size());
    for (const auto& o : origins) {
        RulePtr r = (*init)(rng, &o);
        (*constraint)(*r);
        r->fit(X, y);
        if (counters) counters->add_candidate(*r);
        out.push_back(std::move(r));
    }
    return out;
}

}  // namespace suprb::rd
